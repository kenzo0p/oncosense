"""Stage 4, CT nodules: Grad-CAM for the 3D nodule malignancy model, on its test patches.

    make explain-nodules   # = python -m lungrisk.explain.nodules --config configs/explain.yaml

Grad-CAM (Selvaraju RR, Cogswell M, Das A, et al. Grad-CAM: Visual explanations from
deep networks via gradient-based localization. ICCV 2017, arXiv:1610.02391) at
``explain.nodule.target_layer``, by default ``layer4``, the last convolutional block of
the MONAI 3D ResNet-18: each feature map weighted by the mean gradient of the malignancy
logit, summed, positive part kept and upsampled (trilinear) over the patch. Bright regions
are associated with higher predicted risk (``lungrisk.explain.wording``). On a 48^3 patch
``layer4`` is a 3 x 3 x 3 grid, so the map is coarse: it says which part of the patch the
model used, not the nodule's outline. Each map is scaled to a maximum of 1 (raw maximum:
``cam_max``; an all-zero map means no region raised the logit).

Figure per test patch: the axial, coronal and sagittal slices through the patch centre
(the annotated nodule centre), the patch alone and with the map over it.

Sanity check (Adebayo J, Gilmer J, Muelly M, et al. Sanity checks for saliency maps.
NeurIPS 2018, arXiv:1810.03292), model randomisation: the same Grad-CAM with every
weight of the network re-initialised (seeded), on the same patches, with the same
figure. Per patch, the Spearman rank correlation of the two maps; the heatmap *changed*
if it is below ``explain.nodule.sanity_max_spearman`` (a project setting: the paper
reports correlations without a cut-off), or if exactly one of the two maps is flat. The
check passes when the heatmap changed for more than half of the patches where the two
can be compared. A map that barely changes reflects the input and the architecture,
not what the model learned.

Protocol: the explained run is ``explain.nodule_run`` (``latest`` or a run folder name)
of ``make train-nodules``. Its test patches come from its patch prediction file, read
with its own crop; the reloaded model must reproduce their saved probabilities, else the
run is refused.

Writes ``explanations.json`` (settings, counts, sanity-check summary; aggregate only) and
``figures/gradcam_sanity_spearman.png`` (histogram) to ``reports/runs/<run>/``. Per-patch
maps (``maps/``), both figures per patch (``figures/gradcam_<i>.png`` and
``figures/gradcam_random_<i>.png``; file names carry no ID) and ``nodule_saliency.csv``
go to ``data/processed/explanations/<run>/`` (gitignored: they show patient scans). Must
not import xgboost or shap (see CLAUDE.md). Tests in ``tests/test_explain_nodules.py``.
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
from matplotlib.ticker import MaxNLocator
from torch.utils.data import DataLoader

from lungrisk.common.config import load_config
from lungrisk.common.log import get_logger
from lungrisk.common.predictions import SPLIT_COL, TEST
from lungrisk.common.seeds import set_global_seed
from lungrisk.common.tracking import start_run
from lungrisk.ct.dataset import PATCHES_SUBDIR, NodulePatchDataset, make_patch_transform
from lungrisk.ct.models import build_patch_model, patch_dims
from lungrisk.ct.train import NODULE_STAGE, NODULE_TASK, predict_patches, resolve_device
from lungrisk.explain.runs import LATEST, explanations_dir, resolve_stage_run
from lungrisk.explain.saliency import (
    PROB_TOLERANCE,
    GradCam,
    feature_map_grid,
    map_peak,
    map_rank_correlation,
    normalize_map,
)
from lungrisk.explain.wording import DISCLAIMER, GRAD_CAM_INTERPRETATION, HIGHER

logger = get_logger(__name__)

# A run trained with float16 autocast (CUDA) keeps about 3 significant digits in its saved
# probabilities; recomputing them in float32 differs by up to ~1e-3.
AMP_PROB_TOLERANCE = 1e-2
DEFAULTS: dict[str, Any] = {
    "target_layer": "layer4",  # last convolutional block of the MONAI ResNet
    "max_patches": None,  # None: every test patch
    "batch_size": 8,
    "device": "auto",
    "sanity_check": True,
    "sanity_max_spearman": 0.5,
    "save_figures": True,
}
VIEWS = ("axial", "coronal", "sagittal")


@dataclass
class NoduleExplainResult:
    run_dir: Path
    explained_run: str
    target_layer: str
    feature_map_grid: tuple[int, ...]
    n_patches: int
    sanity: dict[str, Any] | None  # aggregate summary (also in explanations.json)
    # Per-patch outputs (gitignored); kept out of reports/.
    explanations_dir: Path = field(repr=False)
    table_path: Path = field(repr=False)


def nodule_settings(cfg: dict[str, Any]) -> dict[str, Any]:
    """``explain.nodule`` with defaults, checked before anything is read or written."""
    given = dict((cfg.get("explain") or {}).get("nodule") or {})
    unknown = sorted(set(given) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"Unknown explain.nodule setting(s) {unknown}; known: {sorted(DEFAULTS)}")
    s = {**DEFAULTS, **given}
    if not s["target_layer"]:
        raise ValueError("Set explain.nodule.target_layer (e.g. layer4, see configs/explain.yaml)")
    n = s["max_patches"]
    if n is not None and (isinstance(n, bool) or not isinstance(n, int) or n < 1):
        raise ValueError("explain.nodule.max_patches must be a whole number >= 1 or null")
    if isinstance(s["batch_size"], bool) or int(s["batch_size"]) < 1:
        raise ValueError("explain.nodule.batch_size must be >= 1")
    t = s["sanity_max_spearman"]
    if isinstance(t, bool) or not isinstance(t, int | float) or not -1 < t <= 1:
        raise ValueError("explain.nodule.sanity_max_spearman must be in (-1, 1]")
    return s


def orthogonal_slices(
    volume: np.ndarray, centre: Sequence[int] | None = None
) -> dict[str, np.ndarray]:
    """Axial (z), coronal (y) and sagittal (x) slices of a (z, y, x) volume through
    ``centre`` (default: the middle voxel, index n // 2, as the 2D baseline's slices)."""
    volume = np.asarray(volume)
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3-D (z, y, x) volume, got shape {volume.shape}")
    z, y, x = (s // 2 for s in volume.shape) if centre is None else (int(c) for c in centre)
    if not all(0 <= c < n for c, n in zip((z, y, x), volume.shape, strict=True)):
        raise ValueError(f"Slice centre {(z, y, x)} is outside the volume {volume.shape}")
    return dict(zip(VIEWS, (volume[z], volume[:, y], volume[:, :, x]), strict=True))


def patch_cam_figure(
    patch: np.ndarray, cam: np.ndarray, *, title: str, footer: str | None = None
) -> Figure:
    """Three orthogonal slices through the patch centre: the patch (top) and the Grad-CAM
    map over it (bottom). Shows a patient's scan: never save it under reports/."""
    patch, cam = np.asarray(patch), np.asarray(cam)
    if patch.shape != cam.shape:
        raise ValueError("patch and map must have the same shape")
    if not np.isfinite(cam).all() or cam.min() < 0 or cam.max() > 1 + 1e-6:
        raise ValueError("The map must be scaled to [0, 1] (normalize_map)")
    images, heats = orthogonal_slices(patch), orthogonal_slices(cam)
    fig = Figure(figsize=(9, 6.6), layout="constrained")
    axes = fig.subplots(2, 3)
    heat_im = None
    for col, view in enumerate(VIEWS):
        top, bottom = axes[0, col], axes[1, col]
        top.imshow(images[view], cmap="gray", vmin=0, vmax=1, origin="lower")
        bottom.imshow(images[view], cmap="gray", vmin=0, vmax=1, origin="lower")
        heat_im = bottom.imshow(
            heats[view], cmap="inferno", alpha=0.5, vmin=0, vmax=1, origin="lower"
        )
        top.set_title(view)
        for ax in (top, bottom):
            ax.set_axis_off()
    fig.colorbar(heat_im, ax=axes[1, :].tolist(), shrink=0.8, label="Grad-CAM (scaled to max 1)")
    fig.suptitle(f"{title}\nbright = {HIGHER}")
    if footer:
        fig.supxlabel(footer, fontsize="small")
    return fig


def plot_patch_cam(
    patch: np.ndarray,
    cam: np.ndarray,
    path: str | Path,
    *,
    title: str,
    footer: str | None = None,
) -> Path:
    """:func:`patch_cam_figure` saved to ``path`` (only under the gitignored explanations
    folder)."""
    fig = patch_cam_figure(patch, cam, title=title, footer=footer)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    return path


def heatmaps_differ(
    trained: np.ndarray, randomised: np.ndarray, *, max_spearman: float
) -> tuple[float, bool | None]:
    """``(Spearman rho, changed)`` for one patch's two raw maps.

    Changed: rho below ``max_spearman``, or exactly one map flat (constant). Both flat:
    ``None`` (nothing to compare)."""
    a, b = np.ravel(trained), np.ravel(randomised)
    rho = map_rank_correlation(a, b)
    if np.isfinite(rho):
        rho = round(rho, 12)  # identical maps give 1 - 2e-16; that is no change
        return rho, bool(rho < max_spearman)
    flat_a, flat_b = np.ptp(a) == 0, np.ptp(b) == 0
    return float("nan"), (None if flat_a and flat_b else True)


def sanity_summary(
    rhos: Sequence[float], changed: Sequence[bool | None], *, max_spearman: float
) -> dict[str, Any]:
    """Aggregate of the per-patch comparisons (no patient data)."""
    rhos = np.asarray(rhos, dtype=float)
    if len(rhos) != len(changed):
        raise ValueError("rhos and changed must have the same length")
    defined = [c for c in changed if c is not None]
    n_changed = int(sum(defined))
    valid = rhos[np.isfinite(rhos)]
    out: dict[str, Any] = {
        "method": "model randomisation (Adebayo et al., NeurIPS 2018)",
        "randomisation": "every weight re-initialised (seeded)",
        "statistic": "Spearman rank correlation of the trained and randomised maps per patch",
        "max_spearman": float(max_spearman),
        "n_patches": len(rhos),
        "n_compared": len(defined),
        "n_changed": n_changed,
        "n_valid_spearman": len(valid),
    }
    if len(valid):
        out |= {
            "spearman_median": float(np.median(valid)),
            "spearman_mean": float(valid.mean()),
            "spearman_min": float(valid.min()),
            "spearman_max": float(valid.max()),
        }
    out["heatmaps_changed"] = bool(defined) and 2 * n_changed > len(defined)
    return out


def plot_sanity_histogram(rhos: Sequence[float], path: str | Path, *, max_spearman: float) -> Path:
    """Histogram of the per-patch correlations (aggregate; safe for reports/)."""
    rhos = np.asarray(rhos, dtype=float)
    valid = rhos[np.isfinite(rhos)]
    fig = Figure(figsize=(6, 4), layout="constrained")
    ax = fig.subplots()
    ax.hist(valid, bins=np.linspace(-1, 1, 41), color="tab:blue")
    ax.axvline(max_spearman, color="black", linestyle="--", label="changed below this")
    ax.set_xlim(-1, 1)
    ax.set_xlabel("Spearman correlation, trained vs randomised-weights map, per test patch")
    ax.set_ylabel("Patches")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_title(
        f"Grad-CAM sanity check ({len(valid)} of {len(rhos)} patches comparable)",
        fontsize="medium",
    )
    ax.legend(fontsize="small")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    return path


def _patch_title(model: str, i: int, prob: float, label: int) -> str:
    outcome = "malignant" if label else "benign"
    return f"Grad-CAM, {model}: test patch {i + 1}\npredicted risk {prob:.1%}, label {outcome}"


def explain_nodules(cfg: dict[str, Any]) -> NoduleExplainResult:
    patient_col, label_col = cfg["data"]["patient_col"], cfg["data"]["label_col"]
    ecfg = cfg["explain"]
    s = nodule_settings(cfg)
    layer, max_spearman = s["target_layer"], float(s["sanity_max_spearman"])
    out_root = explanations_dir(cfg)

    # Everything that can refuse the run happens before start_run (no empty run folder).
    run = resolve_stage_run(cfg, NODULE_STAGE, ecfg.get("nodule_run", LATEST))
    artifacts, stage_cfg = run.artifacts, run.config
    if artifacts.get("task") != NODULE_TASK:
        raise ValueError(f"Run {run.name!r} is not a nodule malignancy run")
    if int(artifacts.get("dims") or patch_dims(stage_cfg["model"])) != 3:
        raise ValueError(
            f"Run {run.name!r} is the 2D baseline; Grad-CAM over the 3D patch needs the 3D model"
        )
    patch_file = Path(artifacts.get("patch_predictions_path") or "")
    if not patch_file.is_file():
        raise FileNotFoundError(f"Run {run.name!r}: patch predictions {patch_file} not found")
    patches = pd.read_csv(patch_file, dtype={"patch_id": str, patient_col: str})
    test = patches[patches[SPLIT_COL] == TEST].reset_index(drop=True)
    if test.empty:
        raise ValueError(f"Run {run.name!r} has no test patches")
    run_test = set(run.predictions.loc[run.predictions[SPLIT_COL] == TEST, patient_col])
    if set(test[patient_col]) != run_test:
        raise ValueError(f"Run {run.name!r}: its patch and patient predictions disagree")
    if s["max_patches"] is not None:
        test = test.head(int(s["max_patches"]))
    folder = Path(stage_cfg["data"]["patches_dir"]) / PATCHES_SUBDIR
    files = [folder / f"{p}.npy" for p in test["patch_id"]]
    missing = sum(not f.is_file() for f in files)
    if missing:
        raise FileNotFoundError(f"{missing} test patch file(s) of run {run.name!r} not in {folder}")
    crop = int(stage_cfg["augment"]["crop"])
    dataset = NodulePatchDataset(
        files,
        test[label_col].tolist(),
        test[patient_col].tolist(),
        transform=make_patch_transform(stage_cfg["augment"], train=False, dims=3),
        seed=int(cfg["seed"]),
    )
    loader = DataLoader(dataset, batch_size=int(s["batch_size"]), shuffle=False)

    device = resolve_device(s["device"])
    model = build_patch_model(stage_cfg["model"])
    model.load_state_dict(torch.load(run.model_path, map_location="cpu", weights_only=True))
    model = model.to(device).eval()
    grid = feature_map_grid(model, layer, (crop,) * 3)
    probs, _, _ = predict_patches(model, loader, device)
    worst = float(np.max(np.abs(probs - test["prob"].to_numpy(dtype=float))))
    tolerance = AMP_PROB_TOLERANCE if artifacts.get("amp") else PROB_TOLERANCE
    if worst > tolerance:
        raise ValueError(
            f"The nodule model of run {run.name!r} does not reproduce its saved test patch "
            f"predictions (max difference {worst:.2g}): the patches or model changed since"
        )

    with start_run(cfg, name=f"{cfg.get('run_name', 'explain')}_nodules") as this:
        out_dir = out_root / this.dir.name
        (out_dir / "maps").mkdir(parents=True, exist_ok=True)
        cam = GradCam(model, layer)
        random_cam = None
        if s["sanity_check"]:
            set_global_seed(int(cfg["seed"]))
            random_model = build_patch_model(stage_cfg["model"]).to(device).eval()
            random_cam = GradCam(random_model, layer)
        footer = (
            f"{DISCLAIMER} Map: {layer}, a {'x'.join(map(str, grid))} grid upsampled to the "
            f"{crop}^3 patch; slices through the patch centre."
        )

        records: list[dict[str, Any]] = []
        for batch in loader:
            x = batch["image"].to(device)
            maps = cam(x)
            random_maps = random_cam(x) if random_cam is not None else None
            volumes = x[:, 0].cpu().numpy()
            for b in range(len(maps)):
                i = len(records)
                prob, label = float(probs[i]), int(test[label_col].iloc[i])
                scaled, raw_max = normalize_map(maps[b])
                record: dict[str, Any] = {
                    "patch_id": test["patch_id"].iloc[i],
                    patient_col: test[patient_col].iloc[i],
                    label_col: label,
                    "prob": prob,
                    "cam_max": raw_max,
                    **dict(zip(("peak_z", "peak_y", "peak_x"), map_peak(scaled), strict=True)),
                    "map_path": str(out_dir / "maps" / f"map_{i:04d}.npy"),
                }
                np.save(record["map_path"], scaled.astype(np.float16))
                if s["save_figures"]:
                    record["figure_path"] = str(
                        plot_patch_cam(
                            volumes[b],
                            scaled,
                            out_dir / "figures" / f"gradcam_{i:04d}.png",
                            title=_patch_title("trained model", i, prob, label),
                            footer=footer,
                        )
                    )
                if random_maps is not None:
                    r_scaled, r_max = normalize_map(random_maps[b])
                    rho, changed = heatmaps_differ(
                        maps[b], random_maps[b], max_spearman=max_spearman
                    )
                    record |= {
                        "random_cam_max": r_max,
                        "random_model_spearman": rho,
                        "heatmap_changed": changed,
                        "random_map_path": str(out_dir / "maps" / f"random_map_{i:04d}.npy"),
                    }
                    np.save(record["random_map_path"], r_scaled.astype(np.float16))
                    if s["save_figures"]:
                        verdict = {True: "changed", False: "unchanged", None: "not comparable"}
                        record["random_figure_path"] = str(
                            plot_patch_cam(
                                volumes[b],
                                r_scaled,
                                out_dir / "figures" / f"gradcam_random_{i:04d}.png",
                                title=(
                                    f"Grad-CAM, randomised weights (sanity check): test patch "
                                    f"{i + 1}\nSpearman with the trained map {rho:.2f}: "
                                    f"heatmap {verdict[changed]}"
                                ),
                                footer=footer,
                            )
                        )
                records.append(record)
        table = pd.DataFrame(records)
        table_path = out_dir / "nodule_saliency.csv"
        table.to_csv(table_path, index=False)

        sanity = None
        if random_cam is not None:
            sanity = sanity_summary(
                table["random_model_spearman"].to_numpy(dtype=float),
                [None if pd.isna(c) else bool(c) for c in table["heatmap_changed"]],
                max_spearman=max_spearman,
            )
            plot_sanity_histogram(
                table["random_model_spearman"],
                this.figures_dir / "gradcam_sanity_spearman.png",
                max_spearman=max_spearman,
            )
            if not sanity["heatmaps_changed"]:
                logger.warning(
                    "Sanity check not passed: the Grad-CAM maps barely change when the weights "
                    "are randomised, so they mostly reflect the input, not what the model learned"
                )
        summary = {
            "explained_run": run.name,
            "method": "Grad-CAM (Selvaraju et al., ICCV 2017)",
            "interpretation": GRAD_CAM_INTERPRETATION,
            "target_layer": layer,
            "feature_map_grid": list(grid),
            "patch_shape": [crop] * 3,
            "slices": "axial, coronal and sagittal through the patch centre (nodule centre)",
            "n_explained_patches": len(table),
            "n_explained_patients": int(table[patient_col].nunique()),
            "n_zero_maps": int((table["cam_max"] == 0).sum()),
            "max_abs_prob_difference": worst,
            "sanity_check": sanity,
        }
        this.save_metrics({"nodule": summary}, filename="explanations.json")
        this.save_metrics(
            {"explanations_dir": str(out_dir), "explained_runs": {NODULE_STAGE: run.name}},
            filename="artifacts.json",
        )
        logger.info(
            "Grad-CAM (%s, grid %s) for %d test patches%s",
            layer,
            "x".join(map(str, grid)),
            len(table),
            ""
            if sanity is None
            else f"; heatmap changed with random weights for {sanity['n_changed']} of "
            f"{sanity['n_compared']}",
        )

    return NoduleExplainResult(
        run_dir=this.dir,
        explained_run=run.name,
        target_layer=layer,
        feature_map_grid=grid,
        n_patches=len(table),
        sanity=sanity,
        explanations_dir=out_dir,
        table_path=table_path,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Grad-CAM for the 3D nodule model.")
    parser.add_argument("--config", default="configs/explain.yaml", help="YAML config path")
    args = parser.parse_args(argv)

    result = explain_nodules(load_config(args.config))
    grid = "x".join(map(str, result.feature_map_grid))
    print(f"Explained run: {result.explained_run}  ({result.n_patches} test patches)")
    print(f"Grad-CAM at {result.target_layer} (grid {grid})")
    if result.sanity is not None:
        s = result.sanity
        median = f"{s['spearman_median']:.2f}" if "spearman_median" in s else "n/a"
        print(
            f"Sanity check, randomised weights: heatmap changed for {s['n_changed']} of "
            f"{s['n_compared']} patches (median Spearman {median}; changed below "
            f"{s['max_spearman']}): {'passed' if s['heatmaps_changed'] else 'NOT passed'}"
        )
    print(f"Run folder: {result.run_dir}")
    print(f"Maps and figures (gitignored): {result.explanations_dir}")
    print(f"{DISCLAIMER} {GRAD_CAM_INTERPRETATION}")


if __name__ == "__main__":
    main()
