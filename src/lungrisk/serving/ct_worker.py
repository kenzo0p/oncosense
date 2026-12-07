"""A Stage 2 CT model inside its own worker process (torch; never xgboost or shap).

Started only by :mod:`lungrisk.serving.ct_service` (``spawn``), so the API process, which
holds the clinical and fusion models (xgboost, shap), never loads torch: see CLAUDE.md.
Never import this module in the API process. One worker holds one model (``kind``):

* ``scan``: the whole-scan model. An uploaded scan is prepared exactly as the run's
  training data was (:func:`lungrisk.ct.preprocess.preprocess_ct` with the run's saved
  ``preprocess`` settings, including the lung segmentation and its fallback if they were
  used) and scored by the run's weights.
* ``nodule``: the 3D nodule malignancy model. Around each given nodule centre (world mm)
  a patch is cut exactly as ``make patches`` did (:func:`lungrisk.ct.dataset.extract_patch`
  with the settings saved next to the run's patches, stored in their dtype), centre-cropped
  as in evaluation and scored; Grad-CAM (``lungrisk.explain.nodules``) shows where the
  model looked, as a PNG that is returned, never saved.

Nothing about an upload is cached.

Protocol (:func:`serve`): the parent sends ``(command, args)`` and gets back
``("ok", result)`` or ``("error", kind, message)``; ``kind`` is ``"scan"`` when the file
cannot be read or prepared as a CT scan (the client's fault), else ``"internal"``.
Commands in :data:`PROGRESS_COMMANDS` may first send ``("progress", fraction)`` messages
(0 to 1). ``None`` stops the worker.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import numpy as np

_state: dict[str, Any] = {}


class ScanError(ValueError):
    """The uploaded file could not be read or prepared as a CT scan."""


def init_worker(*, kind: str = "scan", **kwargs: Any) -> dict[str, Any]:
    """Load the model of a ``scan`` or ``nodule`` worker."""
    if kind == "nodule":
        return init_nodule_worker(**kwargs)
    if kind != "scan":
        raise ValueError(f"Unknown CT worker kind {kind!r}")
    return init_scan_worker(**kwargs)


def init_scan_worker(
    *,
    model_cfg: dict[str, Any],
    preprocess_cfg: dict[str, Any],
    weights_path: str,
    device: str,
    seed: int,
) -> dict[str, Any]:
    import torch

    from lungrisk.common.seeds import set_global_seed
    from lungrisk.ct.models import build_ct_model
    from lungrisk.ct.preprocess import check_preprocess_config, make_segmenter
    from lungrisk.ct.train import resolve_device

    check_preprocess_config(preprocess_cfg)
    set_global_seed(seed)
    dev = resolve_device(device)
    model = build_ct_model(model_cfg)
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    segmenter, unavailable = make_segmenter(preprocess_cfg)
    _state.update(
        kind="scan",
        model=model.to(dev).eval(),
        device=dev,
        preprocess=preprocess_cfg,
        segmenter=segmenter,
        unavailable=unavailable,
    )
    return {"device": str(dev)}


def init_nodule_worker(
    *,
    model_cfg: dict[str, Any],
    augment_cfg: dict[str, Any],
    patch_settings: dict[str, Any],
    weights_path: str,
    device: str,
    seed: int,
    target_layer: str,
) -> dict[str, Any]:
    import torch

    from lungrisk.common.seeds import set_global_seed
    from lungrisk.ct.dataset import make_patch_transform
    from lungrisk.ct.models import build_patch_model
    from lungrisk.ct.train import resolve_device
    from lungrisk.explain.saliency import GradCam, feature_map_grid

    set_global_seed(seed)
    dev = resolve_device(device)
    model = build_patch_model(model_cfg)
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    model = model.to(dev).eval()
    crop = int(augment_cfg["crop"])
    grid = feature_map_grid(model, target_layer, (crop,) * 3)  # refuses a too-coarse layer
    _state.update(
        kind="nodule",
        model=model,
        device=dev,
        augment=augment_cfg,
        transform=make_patch_transform(augment_cfg, train=False, dims=3),
        settings=patch_settings,
        cam=GradCam(model, target_layer),
        layer=target_layer,
        grid=tuple(int(g) for g in grid),
        crop=crop,
    )
    return {"device": str(dev), "target_layer": target_layer, "feature_map_grid": list(grid)}


def _need(kind: str) -> None:
    if _state.get("kind") != kind:
        raise RuntimeError(f"This CT worker holds the {_state.get('kind')} model, not {kind}")


def _read_scan(path: str) -> Any:
    from lungrisk.ct.io import read_ct

    try:
        image = read_ct(path)
    except Exception as exc:  # unreadable upload: message without the server's paths
        raise ScanError(f"Could not read the file as a CT scan ({type(exc).__name__})") from exc
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ScanError(
            f"Expected a 3D single-channel CT volume, got a {image.GetDimension()}D image "
            f"with {image.GetNumberOfComponentsPerPixel()} channel(s)"
        )
    return image


def _score(volume: np.ndarray) -> float:
    """Probability for one prepared (z, y, x) volume, fed as in training (1, 1, z, y, x)."""
    import torch

    if volume.ndim != 3:
        raise ValueError(f"Expected a 3D volume, got shape {volume.shape}")
    x = torch.from_numpy(np.ascontiguousarray(volume, dtype=np.float32))[None, None]
    with torch.no_grad():
        logit = _state["model"](x.to(_state["device"])).reshape(-1)[0]
    return float(torch.sigmoid(logit).item())


def predict_scan(path: str) -> dict[str, float]:
    """Read a scan (file or single-series DICOM folder), prepare it, return its probability."""
    from lungrisk.ct.preprocess import preprocess_ct

    _need("scan")
    image = _read_scan(path)
    try:
        volume = preprocess_ct(
            image,
            _state["preprocess"],
            segmenter=_state["segmenter"],
            unavailable=_state["unavailable"],
        ).network_input
    except Exception as exc:
        raise ScanError(f"Could not prepare the scan: {type(exc).__name__}: {exc}") from exc
    return {"probability": _score(volume)}


def _scan_extent(geometry: Any) -> str:
    """The scan's world bounding box (mm), for messages about centres outside it."""
    size = np.asarray(geometry.size, dtype=float)
    corners = np.array(np.meshgrid(*[(-0.5, s - 0.5) for s in size], indexing="ij"))
    world = geometry.voxel_to_world(corners.reshape(3, -1).T)
    low, high = world.min(axis=0), world.max(axis=0)
    return ", ".join(
        f"{a} {lo:.1f} to {hi:.1f}" for a, lo, hi in zip("xyz", low, high, strict=True)
    )


def nodule_patches(image: Any, centres: list[list[float]]) -> np.ndarray:
    """(n, z, y, x) float32 patches around ``centres`` (world mm), as ``make patches`` wrote
    them (its settings, stored in its dtype) and the trainer read them back."""
    from lungrisk.common.coordinates import ImageGeometry
    from lungrisk.ct.dataset import extract_patch
    from lungrisk.ct.deid import strip_metadata

    s = _state["settings"]
    image, _ = strip_metadata(image)
    geometry = ImageGeometry.from_image(image)
    patches = []
    for i, centre in enumerate(centres):
        if not bool(geometry.contains(geometry.world_to_voxel(centre))):
            raise ScanError(
                f"Nodule {i + 1} is outside the scan (world mm: {_scan_extent(geometry)})"
            )
        patch = extract_patch(
            image, centre, size=s["size"], spacing=s["spacing_mm"], hu_window=s["hu_window"]
        )
        patches.append(patch.astype(s["dtype"]).astype(np.float32))
    return np.stack(patches)


def _model_input(patches: np.ndarray) -> Any:
    """(n, z, y, x) patches -> (n, 1, c, c, c) tensor, centre-cropped as in evaluation."""
    import torch

    items = [_state["transform"]({"image": p[None]})["image"] for p in patches]
    x = torch.stack([torch.as_tensor(np.asarray(i), dtype=torch.float32) for i in items])
    return x.contiguous().to(_state["device"])


def predict_nodules(path: str, centres: list[list[float]]) -> dict[str, Any]:
    """Score the nodules at ``centres`` (world mm) of a scan; Grad-CAM PNG for each."""
    import io

    import torch

    from lungrisk.explain.nodules import patch_cam_figure
    from lungrisk.explain.saliency import normalize_map
    from lungrisk.explain.wording import DISCLAIMER

    _need("nodule")
    if not centres:
        raise ScanError("Give at least one nodule centre")
    x = _model_input(nodule_patches(_read_scan(path), centres))
    with torch.no_grad():
        logits = _state["model"](x).reshape(-1)
    probs = torch.sigmoid(logits.float()).cpu().numpy().astype(float)
    maps = _state["cam"](x)
    footer = (
        f"{DISCLAIMER} Map: {_state['layer']}, a {'x'.join(map(str, _state['grid']))} grid "
        f"upsampled to the {_state['crop']}^3 patch; slices through the nodule centre."
    )
    nodules = []
    for i, prob in enumerate(probs):
        scaled, raw_max = normalize_map(maps[i])
        fig = patch_cam_figure(
            x[i, 0].cpu().numpy(),
            scaled,
            title=f"Nodule {i + 1}: predicted risk {prob:.1%}",
            footer=footer,
        )
        buf = io.BytesIO()
        fig.savefig(buf, dpi=110, format="png")
        nodules.append({"probability": float(prob), "cam_max": raw_max, "png": buf.getvalue()})
    return {"nodules": nodules}


def analyse_nodules(
    path: str,
    centres: list[list[float]],
    progress: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    """Score the nodules at ``centres`` (world mm) of a scan one at a time, as
    :func:`predict_nodules` (same patches, model and Grad-CAM) but without figures.

    For each nodule: its probability, the centre-cropped patch the model saw and its
    Grad-CAM map scaled to [0, 1], both (c, c, c) float16 (z, y, x), for the caller to
    keep with that patient's explanations. ``progress(fraction)`` follows each step.
    """
    import torch

    from lungrisk.explain.saliency import normalize_map

    _need("nodule")
    report = progress or (lambda fraction: None)
    if not centres:
        raise ScanError("Give at least one nodule centre")
    image = _read_scan(path)
    report(0.2)
    patches = nodule_patches(image, centres)  # every centre is checked before scoring
    report(0.3)
    nodules = []
    for i in range(len(patches)):
        x = _model_input(patches[i : i + 1])
        with torch.no_grad():
            logit = _state["model"](x).reshape(-1)[0]
        scaled, raw_max = normalize_map(_state["cam"](x)[0])
        nodules.append(
            {
                "probability": float(torch.sigmoid(logit.float()).item()),
                "cam_max": raw_max,
                "patch": x[0, 0].cpu().numpy().astype(np.float16),
                "cam": scaled.astype(np.float16),
            }
        )
        report(0.3 + 0.7 * (i + 1) / len(patches))
    return {"nodules": nodules, "feature_map_grid": list(_state["grid"]), "crop": _state["crop"]}


def verify_patches(files: list[str], saved: list[float], amp: bool) -> dict[str, float]:
    """Largest difference between the model's probabilities for saved patch files (read as
    in training) and the run's saved ones, with the tolerance Stage 4 uses."""
    from torch.utils.data import DataLoader

    from lungrisk.ct.dataset import NodulePatchDataset
    from lungrisk.ct.train import predict_patches
    from lungrisk.explain.nodules import AMP_PROB_TOLERANCE
    from lungrisk.explain.saliency import PROB_TOLERANCE

    _need("nodule")
    dataset = NodulePatchDataset(
        files, [0] * len(files), ["-"] * len(files), transform=_state["transform"]
    )
    probs, _, _ = predict_patches(_state["model"], DataLoader(dataset), _state["device"])
    worst = float(np.max(np.abs(probs - np.asarray(saved, dtype=float))))
    return {"max_difference": worst, "tolerance": AMP_PROB_TOLERANCE if amp else PROB_TOLERANCE}


def cached_probabilities(stage_cfg: dict[str, Any], patients: list[Any]) -> dict[str, Any]:
    """Probabilities for ``patients`` from the run's preprocessed cache (to verify the run).

    Returns ``{"unavailable": reason}`` when the cache is missing, was made with other
    settings, or lacks a patient.
    """
    from lungrisk.ct.cohort import VOLUME_COL
    from lungrisk.ct.data import load_processed_manifest

    _need("scan")
    try:
        manifest = load_processed_manifest(stage_cfg)
    except (FileNotFoundError, ValueError) as exc:
        return {"unavailable": f"preprocessed CT cache not usable: {exc}"}
    manifest = manifest.set_index(stage_cfg["data"]["patient_col"])
    absent = [p for p in patients if p not in manifest.index]
    if absent:
        return {"unavailable": f"{len(absent)} test patient(s) are not in the CT cache"}
    paths = manifest.loc[patients, VOLUME_COL]
    return {"probabilities": [_score(np.load(Path(p))) for p in paths]}


def loaded_modules() -> list[str]:
    """Top-level modules loaded in this process (tests check torch/xgboost separation)."""
    return sorted({name.split(".")[0] for name in sys.modules})


def sleep(seconds: float) -> None:
    """Block the worker (tests of the parent's timeout handling)."""
    import time

    time.sleep(seconds)


def sleep_with_progress(
    seconds: float, steps: int, progress: Callable[[float], None] | None = None
) -> int:
    """Report ``steps`` progress messages over ``seconds`` (tests of the protocol)."""
    import time

    for i in range(steps):
        time.sleep(seconds / max(steps, 1))
        if progress is not None:
            progress((i + 1) / steps)
    return steps


COMMANDS: dict[str, Callable[..., Any]] = {
    "predict_scan": predict_scan,
    "cached_probabilities": cached_probabilities,
    "predict_nodules": predict_nodules,
    "analyse_nodules": analyse_nodules,
    "verify_patches": verify_patches,
    "loaded_modules": loaded_modules,
    "sleep": sleep,
    "sleep_with_progress": sleep_with_progress,
}
# Commands that take a ``progress`` callback (sent to the parent as ("progress", f)).
PROGRESS_COMMANDS = frozenset({"analyse_nodules", "sleep_with_progress"})


def serve(conn: Connection, init_kwargs: dict[str, Any]) -> None:
    """Worker main loop: load the model, then answer commands until ``None`` or EOF."""
    try:
        info = init_worker(**init_kwargs)
    except Exception as exc:
        conn.send(("error", "internal", f"CT worker failed to start: {type(exc).__name__}: {exc}"))
        conn.close()
        return
    conn.send(("ok", info))
    while True:
        try:
            message = conn.recv()
        except (EOFError, OSError):  # parent went away
            return
        if message is None:
            conn.close()
            return
        command, args = message
        kwargs = {}
        if command in PROGRESS_COMMANDS:
            kwargs["progress"] = lambda fraction: conn.send(("progress", float(fraction)))
        try:
            conn.send(("ok", COMMANDS[command](*args, **kwargs)))
        except ScanError as exc:
            conn.send(("error", "scan", str(exc)))
        except Exception as exc:
            conn.send(("error", "internal", f"{type(exc).__name__}: {exc}"))
