"""Stage 4, CT: Grad-CAM saliency maps for the Stage 2 CT model.

    make explain-ct   # = python -m lungrisk.explain.saliency --config configs/explain.yaml

Grad-CAM (Selvaraju RR, Cogswell M, Das A, et al. Grad-CAM: Visual explanations from
deep networks via gradient-based localization. ICCV 2017, arXiv:1610.02391): weight
each feature map of ``explain.ct.target_layer`` by the mean gradient of the cancer logit,
sum them, keep the positive part and upsample (trilinear) to the input volume. A high
value marks a region associated with higher predicted risk (its features raised the
logit); regions associated with lower predicted risk are 0. Each map is scaled so its
maximum is 1 (the raw maximum is kept as ``cam_max``); an all-zero map means no region
raised the logit. Every output uses the wording of ``lungrisk.explain.wording``.

Maps are in the space of the Stage 2 cache (lung-cropped, resampled, resized), and only
as fine as the target layer's grid (see ``configs/explain.yaml``). They show where the
model looked, not a lesion segmentation or a diagnosis. The 3D nodule model is explained
by ``lungrisk.explain.nodules``.

Sanity check (Adebayo J, Gilmer J, Muelly M, et al. Sanity checks for saliency maps.
NeurIPS 2018, arXiv:1810.03292), model randomisation: per patient, the Spearman rank
correlation between the trained model's map and the map from the same network with
random weights. Values near 1 mean the map mostly reflects the input and architecture,
not what the model learned.

Protocol: the explained run is ``explain.ct_run`` (``latest`` or a run folder name).
Volumes come from the cache, checked against that run's preprocessing settings; the
explained patients are its test patients (``explain.ct.max_patients`` first by ID). The
reloaded model must reproduce the run's saved test probabilities, else the run is
refused.

Writes ``explanations.json`` (settings, counts, sanity-check summary; aggregate only)
to ``reports/runs/<run>/``. Per-patient maps (``maps/map_<i>.npy``, float16), overlays
and ``ct_saliency.csv`` go to ``data/processed/explanations/<run>/`` (gitignored: they
are derived from patient scans). Must not import xgboost or shap (see CLAUDE.md).
Tests in ``tests/test_explain_saliency.py``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure
from torch import nn
from torch.utils.data import DataLoader

from lungrisk.common.config import load_config
from lungrisk.common.log import get_logger
from lungrisk.common.predictions import PROB_COL, SPLIT_COL, TEST
from lungrisk.common.seeds import set_global_seed
from lungrisk.common.tracking import start_run
from lungrisk.ct.cohort import VOLUME_COL
from lungrisk.ct.data import CTVolumeDataset, load_processed_manifest
from lungrisk.ct.models import build_ct_model
from lungrisk.ct.train import predict, resolve_device
from lungrisk.explain.runs import LATEST, explanations_dir, resolve_stage_run
from lungrisk.explain.wording import DISCLAIMER, GRAD_CAM_INTERPRETATION, HIGHER

logger = get_logger(__name__)

PROB_TOLERANCE = 1e-4  # float32 CPU/GPU differences; larger means data or model changed


@dataclass
class CTExplainResult:
    run_dir: Path
    explained_run: str
    feature_map_grid: tuple[int, ...]
    n_patients: int
    sanity_spearman: list[float] = field(repr=False)  # per patient; NaN if undefined
    # Per-patient outputs (gitignored); kept out of reports/.
    table_path: Path = field(repr=False)


def _identity(x: torch.Tensor) -> torch.Tensor:
    return x


def feature_map_grid(model: nn.Module, layer: str, shape: Sequence[int]) -> tuple[int, ...]:
    """Spatial size of ``layer``'s output for a ``(1, 1, *shape)`` input."""
    modules = dict(model.named_modules())
    if layer not in modules:
        top = [name for name, _ in model.named_children()]
        raise ValueError(f"explain.ct.target_layer {layer!r} is not a layer of the model {top}")
    captured: list[tuple[int, ...]] = []
    handle = modules[layer].register_forward_hook(
        lambda _m, _i, out: captured.append(tuple(out.shape[2:]))
    )
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            model(torch.zeros(1, 1, *[int(s) for s in shape], device=_device_of(model)))
    finally:
        handle.remove()
        model.train(was_training)
    if not captured or len(captured[0]) != len(shape):
        raise ValueError(f"Layer {layer!r} does not produce a {len(shape)}-D feature map")
    grid = captured[0]
    if all(g == 1 for g in grid):
        raise ValueError(
            f"Layer {layer!r} gives a 1x1x1 map for volumes of shape {tuple(shape)}, so "
            "Grad-CAM would be constant; choose an earlier layer"
        )
    return grid


def _device_of(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


class GradCam:
    """Raw Grad-CAM maps (upsampled, not normalised) for a one-logit model.

    Uses MONAI's implementation with an identity post-processing: MONAI's default
    normaliser maps (min, max) to (1, 0), which would invert the map.
    """

    def __init__(self, model: nn.Module, target_layer: str) -> None:
        from monai.visualize import GradCAM

        self._cam = GradCAM(nn_module=model, target_layers=target_layer, postprocessing=_identity)

    def __call__(self, volumes: torch.Tensor) -> np.ndarray:
        """``volumes``: (batch, 1, z, y, x) -> maps (batch, z, y, x), float32, >= 0."""
        # Gradients w.r.t. the input are not used; requiring them keeps PyTorch's
        # full-backward hooks well defined when the target layer is the first one.
        volumes = volumes.detach().requires_grad_(True)
        with torch.enable_grad():
            maps = self._cam(volumes, class_idx=0)
        return maps[:, 0].detach().cpu().numpy().astype(np.float32)


def normalize_map(cam: np.ndarray) -> tuple[np.ndarray, float]:
    """Scale a map so its maximum is 1; return ``(scaled, raw maximum)``.

    An all-zero map stays zero. Rejects NaN and negative values (Grad-CAM is >= 0).
    """
    cam = np.asarray(cam, dtype=np.float64)
    if not np.isfinite(cam).all():
        raise ValueError("Saliency map contains NaN or inf")
    if (cam < -1e-6).any():
        raise ValueError("Grad-CAM maps must be non-negative")
    cam = np.clip(cam, 0, None)
    peak = float(cam.max()) if cam.size else 0.0
    if peak == 0.0:
        return np.zeros_like(cam, dtype=np.float32), 0.0
    return (cam / peak).astype(np.float32), peak


def map_rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation of two maps (NaN if either is constant)."""
    from scipy.stats import spearmanr

    a, b = np.ravel(a), np.ravel(b)
    if a.shape != b.shape:
        raise ValueError("Maps must have the same shape")
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def map_peak(cam: np.ndarray) -> tuple[int, ...]:
    return tuple(int(i) for i in np.unravel_index(int(np.argmax(cam)), cam.shape))


def plot_overlay(volume: np.ndarray, cam: np.ndarray, path: str | Path, *, title: str) -> Path:
    """Axial, coronal and sagittal slices through the map's peak, map over the volume.

    Shows a patient's scan: save only under the gitignored explanations folder.
    """
    if volume.shape != cam.shape or volume.ndim != 3:
        raise ValueError("volume and map must be 3-D with the same shape")
    z, y, x = map_peak(cam)
    views = (
        ("axial", volume[z], cam[z]),
        ("coronal", volume[:, y], cam[:, y]),
        ("sagittal", volume[:, :, x], cam[:, :, x]),
    )
    fig = Figure(figsize=(9, 3.4), layout="constrained")
    for ax, (name, img, heat) in zip(fig.subplots(1, 3), views, strict=True):
        ax.imshow(img, cmap="gray", origin="lower")
        ax.imshow(heat, cmap="inferno", alpha=0.45, vmin=0, vmax=1, origin="lower")
        ax.set_title(name)
        ax.set_axis_off()
    fig.suptitle(f"{title}\nbright = {HIGHER}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    return path


def _load_model(model_cfg: dict[str, Any], weights: Path | None, device: torch.device) -> nn.Module:
    model = build_ct_model(model_cfg)
    if weights is not None:
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def explain_ct(cfg: dict[str, Any]) -> CTExplainResult:
    patient_col, label_col = cfg["data"]["patient_col"], cfg["data"]["label_col"]
    ecfg = cfg["explain"]
    ccfg = ecfg.get("ct") or {}
    layer = ccfg.get("target_layer")
    if not layer:
        raise ValueError("Set explain.ct.target_layer (see configs/explain.yaml)")
    batch_size = int(ccfg.get("batch_size", 2))
    max_patients = ccfg.get("max_patients")
    out_root = explanations_dir(cfg)

    # Everything that can refuse the run happens before start_run (no empty run folder).
    run = resolve_stage_run(cfg, "ct", ecfg.get("ct_run", LATEST))
    stage_cfg = run.config
    manifest = load_processed_manifest(stage_cfg).set_index(patient_col)
    test = run.predictions[run.predictions[SPLIT_COL] == TEST].sort_values(patient_col)
    if max_patients is not None:
        if int(max_patients) < 1:
            raise ValueError("explain.ct.max_patients must be >= 1 or null")
        test = test.head(int(max_patients))
    absent = set(test[patient_col]) - set(manifest.index)
    if absent:
        raise ValueError(f"{len(absent)} test patient(s) of run {run.name!r} are not in the cache")
    rows = manifest.loc[test[patient_col]]
    if not (rows[label_col].to_numpy() == test[label_col].to_numpy()).all():
        raise ValueError(f"Labels in the CT cache differ from run {run.name!r}")

    device = resolve_device(ccfg.get("device", "auto"))
    model = _load_model(stage_cfg["model"], run.model_path, device)
    shape = stage_cfg["preprocess"]["output_shape"]
    grid = feature_map_grid(model, layer, shape)
    loader = DataLoader(
        CTVolumeDataset(rows[VOLUME_COL].tolist(), rows[label_col].tolist()),
        batch_size=batch_size,
        shuffle=False,
    )
    probs, _, _ = predict(model, loader, device)
    worst = float(np.max(np.abs(probs - test[PROB_COL].to_numpy())))
    if worst > PROB_TOLERANCE:
        raise ValueError(
            f"The CT model of run {run.name!r} does not reproduce its saved test predictions "
            f"(max difference {worst:.2g}): the cache or model changed since"
        )

    with start_run(cfg, name=f"{cfg.get('run_name', 'explain')}_ct") as this:
        out_dir = out_root / this.dir.name
        (out_dir / "maps").mkdir(parents=True, exist_ok=True)
        cam = GradCam(model, layer)
        random_cam = None
        if ccfg.get("sanity_check", True):
            set_global_seed(cfg["seed"])
            random_cam = GradCam(_load_model(stage_cfg["model"], None, device), layer)

        records, i = [], 0
        for x, _ in loader:
            x = x.to(device)
            maps = cam(x)
            random_maps = random_cam(x) if random_cam is not None else None
            volumes = x[:, 0].cpu().numpy()
            for b in range(len(maps)):
                scaled, raw_max = normalize_map(maps[b])
                map_path = out_dir / "maps" / f"map_{i:04d}.npy"
                np.save(map_path, scaled.astype(np.float16))
                record = {
                    patient_col: test[patient_col].iloc[i],
                    label_col: int(test[label_col].iloc[i]),
                    PROB_COL: float(probs[i]),
                    "cam_max": raw_max,
                    **dict(zip(("peak_z", "peak_y", "peak_x"), map_peak(scaled), strict=True)),
                    "map_path": str(map_path),
                    "random_model_spearman": (
                        map_rank_correlation(maps[b], random_maps[b])
                        if random_maps is not None
                        else float("nan")
                    ),
                }
                if ccfg.get("save_overlays", True):
                    record["overlay_path"] = str(
                        plot_overlay(
                            volumes[b],
                            scaled,
                            out_dir / "overlays" / f"overlay_{i:04d}.png",
                            title=f"p = {probs[i]:.2f}, label = {record[label_col]}",
                        )
                    )
                records.append(record)
                i += 1
        table = pd.DataFrame(records)
        table_path = out_dir / "ct_saliency.csv"
        table.to_csv(table_path, index=False)

        rho = table["random_model_spearman"].to_numpy(dtype=float)
        valid = rho[np.isfinite(rho)]
        sanity: dict[str, Any] = {
            "method": "model randomisation (Adebayo et al., NeurIPS 2018)",
            "n_valid": len(valid),
        }
        if len(valid):
            sanity |= {
                "spearman_mean": float(valid.mean()),
                "spearman_median": float(np.median(valid)),
                "spearman_min": float(valid.min()),
                "spearman_max": float(valid.max()),
            }
        summary = {
            "explained_run": run.name,
            "method": "Grad-CAM",
            "interpretation": GRAD_CAM_INTERPRETATION,
            "target_layer": layer,
            "feature_map_grid": list(grid),
            "volume_shape": list(shape),
            "n_explained_patients": len(table),
            "n_zero_maps": int((table["cam_max"] == 0).sum()),
            "max_abs_prob_difference": worst,
            "sanity_check": sanity if random_cam is not None else None,
        }
        this.save_metrics({"ct": summary}, filename="explanations.json")
        this.save_metrics(
            {"explanations_dir": str(out_dir), "explained_runs": {"ct": run.name}},
            filename="artifacts.json",
        )
        logger.info(
            "Grad-CAM (%s, grid %s) for %d test patients; random-model Spearman median %s",
            layer,
            "x".join(map(str, grid)),
            len(table),
            f"{np.median(valid):.2f}" if len(valid) else "n/a",
        )

    return CTExplainResult(
        run_dir=this.dir,
        explained_run=run.name,
        feature_map_grid=grid,
        n_patients=len(table),
        sanity_spearman=rho.tolist(),
        table_path=table_path,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Grad-CAM saliency maps for the Stage 2 model.")
    parser.add_argument("--config", default="configs/explain.yaml", help="YAML config path")
    args = parser.parse_args(argv)

    result = explain_ct(load_config(args.config))
    valid = [r for r in result.sanity_spearman if np.isfinite(r)]
    print(f"Explained run: {result.explained_run}  ({result.n_patients} test patients)")
    print(f"Grad-CAM grid: {'x'.join(map(str, result.feature_map_grid))}")
    if valid:
        print(f"Random-model Spearman (median): {np.median(valid):.2f}  (near 1 = suspicious)")
    print(f"Run folder: {result.run_dir}")
    print(f"{DISCLAIMER} {GRAD_CAM_INTERPRETATION}")


if __name__ == "__main__":
    main()
