"""The Stage 2 CT model inside its own worker process (torch; never xgboost or shap).

Started only by :mod:`lungrisk.serving.ct_service` (``spawn``), so the API process, which
holds the clinical and fusion models (xgboost, shap), never loads torch: see CLAUDE.md.
Never import this module in the API process.

An uploaded scan is prepared exactly as the run's training data was
(:func:`lungrisk.ct.cohort.preprocess_scan` with the run's saved ``preprocess``
settings, including the lungmask segmentation if it was used) and scored by the run's
weights.

Protocol (:func:`serve`): the parent sends ``(command, args)`` and gets back
``("ok", result)`` or ``("error", kind, message)``; ``kind`` is ``"scan"`` when the file
cannot be read or prepared as a CT scan (the client's fault), else ``"internal"``.
``None`` stops the worker.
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


def init_worker(
    *,
    model_cfg: dict[str, Any],
    preprocess_cfg: dict[str, Any],
    weights_path: str,
    device: str,
    seed: int,
) -> dict[str, Any]:
    import torch

    from lungrisk.common.seeds import set_global_seed
    from lungrisk.ct.cohort import check_preprocess_config
    from lungrisk.ct.model import build_ct_model
    from lungrisk.ct.train import resolve_device

    check_preprocess_config(preprocess_cfg)
    set_global_seed(seed)
    dev = resolve_device(device)
    model = build_ct_model(model_cfg)
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    segmenter = None
    if preprocess_cfg.get("lung_mask", True):
        from lungrisk.ct.segment import make_lung_segmenter

        segmenter = make_lung_segmenter(
            model=preprocess_cfg.get("lungmask_model", "R231"),
            force_cpu=preprocess_cfg.get("force_cpu", False),
        )
    _state.update(
        model=model.to(dev).eval(), device=dev, preprocess=preprocess_cfg, segmenter=segmenter
    )
    return {"device": str(dev)}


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
    from lungrisk.ct.cohort import preprocess_scan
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
    try:
        volume = preprocess_scan(image, _state["preprocess"], segmenter=_state["segmenter"])
    except Exception as exc:
        raise ScanError(f"Could not prepare the scan: {type(exc).__name__}: {exc}") from exc
    return {"probability": _score(volume)}


def cached_probabilities(stage_cfg: dict[str, Any], patients: list[Any]) -> dict[str, Any]:
    """Probabilities for ``patients`` from the run's preprocessed cache (to verify the run).

    Returns ``{"unavailable": reason}`` when the cache is missing, was made with other
    settings, or lacks a patient.
    """
    from lungrisk.ct.cohort import VOLUME_COL
    from lungrisk.ct.data import load_processed_manifest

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


COMMANDS: dict[str, Callable[..., Any]] = {
    "predict_scan": predict_scan,
    "cached_probabilities": cached_probabilities,
    "loaded_modules": loaded_modules,
    "sleep": sleep,
}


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
        try:
            conn.send(("ok", COMMANDS[command](*args)))
        except ScanError as exc:
            conn.send(("error", "scan", str(exc)))
        except Exception as exc:
            conn.send(("error", "internal", f"{type(exc).__name__}: {exc}"))
