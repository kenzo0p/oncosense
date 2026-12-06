"""CT preprocessing: transforms, the per-scan pipeline, and a parallel caching CLI.

Pipeline (:func:`preprocess_ct`), settings from ``preprocess`` in ``configs/ct.yaml``:

0. De-identify: drop all image metadata (``lungrisk.ct.deid``); for DICOM input the
   patient attributes are also checked against everything written to the cache.
1. Lung mask on the original grid: lungmask (``lung_mask_method: lungmask``, R231)
   with the threshold + connected-components fallback (``lung_mask_fallback:
   threshold``), or the threshold method alone (``lung_mask_method: threshold``).
2. Resample to ``target_spacing_mm``: linear for the image, nearest neighbour for the
   mask, physical extent kept.
3. Crop to the lung bounding box plus ``crop_margin_mm`` on every side (whole voxels,
   rounded up; clipped to the scan).
4. Clip HU to ``hu_window`` and scale to [0, 1].
5. Network input: pad to a cube (``keep_aspect``) and resize to ``output_shape``.

The result is cached by :mod:`lungrisk.ct.cache` (``.npy`` + JSON sidecar with origin,
spacing, direction and crop offset, so nodule coordinates map both ways).

CLI, for a folder of scans (files: .mhd, .mha, .nii(.gz), .nrrd; and sub-folders that
each hold one DICOM series)::

    python -m lungrisk.ct.preprocess --input data/raw/luna16 \\
        --output data/processed/ct_cache --workers 4    # or: make preprocess-ct-folder

Scans already cached with the same settings are skipped (``--force`` redoes them).
``make preprocess-ct`` (``lungrisk.ct.cohort``) runs the same code on the Stage 2
manifest. Tests in ``tests/test_ct_preprocess.py`` and ``tests/test_ct_cache.py``.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing
import os
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk
import yaml

from lungrisk.common.config import load_config
from lungrisk.common.coordinates import ImageGeometry
from lungrisk.common.log import get_logger
from lungrisk.ct.cache import (
    CACHE_DTYPES,
    FAILURES_FILE,
    INDEX_FILE,
    SETTINGS_FILE,
    cache_key,
    geometry_to_dict,
    is_cached,
    read_sidecar,
    settings_digest,
    sidecar_path,
    write_scan_cache,
)
from lungrisk.ct.deid import source_identifiers, strip_metadata
from lungrisk.ct.io import find_dicom_folders, read_ct, scan_index, to_array
from lungrisk.ct.segment import METHODS, Segmenter, make_lung_segmenter, threshold_lung_mask

logger = get_logger(__name__)

# Air is -1000 HU by definition: HU = 1000 * (mu - mu_water) / (mu_water - mu_air), so
# water = 0 and air = -1000. Source: Bushberg JT, Seibert JA, Leidholdt EM, Boone JM.
# The Essential Physics of Medical Imaging. 3rd ed. Lippincott Williams & Wilkins; 2012
# (Computed Tomography chapter). Used to fill voxels resampled from outside the scan,
# and as the floor of the threshold fallback (padding outside the field of view).
HU_AIR = -1000.0

_INTERPOLATORS = {
    "linear": sitk.sitkLinear,
    "bspline": sitk.sitkBSpline,
    "nearest": sitk.sitkNearestNeighbor,  # use for label masks
}
FALLBACKS = (None, "threshold")


# --- transforms ------------------------------------------------------------------------


def window_and_scale(volume: np.ndarray, hu_min: float, hu_max: float) -> np.ndarray:
    """Clip intensities to ``[hu_min, hu_max]`` and rescale linearly to ``[0, 1]`` float32."""
    if hu_min is None or hu_max is None:
        raise ValueError("hu_min and hu_max are required; set preprocess.hu_window in config")
    if not hu_min < hu_max:
        raise ValueError(f"hu_min ({hu_min}) must be < hu_max ({hu_max})")
    clipped = np.clip(np.asarray(volume, dtype=np.float32), hu_min, hu_max)
    return (clipped - hu_min) / np.float32(hu_max - hu_min)


def resample_to_spacing(
    image: sitk.Image,
    spacing: Sequence[float],
    *,
    interpolator: str = "linear",
    default_value: float = HU_AIR,
) -> sitk.Image:
    """Resample ``image`` to ``spacing`` (mm, in x, y, z order), keeping its physical extent.

    The new grid keeps the origin and direction; its size is ``round(size * spacing /
    new_spacing)`` per axis. Use ``interpolator="nearest"`` and ``default_value=0`` for
    label masks.
    """
    if len(spacing) != image.GetDimension():
        raise ValueError(f"spacing needs {image.GetDimension()} values, got {len(spacing)}")
    if any(s <= 0 for s in spacing):
        raise ValueError("spacing values must be positive")
    if interpolator not in _INTERPOLATORS:
        raise ValueError(f"interpolator must be one of {sorted(_INTERPOLATORS)}")

    old_size = np.array(image.GetSize())
    old_spacing = np.array(image.GetSpacing())
    new_spacing = np.array(spacing, dtype=float)
    new_size = np.maximum(np.round(old_size * old_spacing / new_spacing), 1).astype(int)

    return sitk.Resample(
        image,
        [int(s) for s in new_size],
        sitk.Transform(),
        _INTERPOLATORS[interpolator],
        image.GetOrigin(),
        [float(s) for s in new_spacing],
        image.GetDirection(),
        float(default_value),
        image.GetPixelID(),
    )


def mask_bbox(mask: np.ndarray, margin: int | Sequence[int] = 0) -> tuple[slice, ...]:
    """Slices of the bounding box of non-zero ``mask`` voxels, grown by ``margin`` voxels
    (one value, or one per array axis) on every side and clipped to the array."""
    margins = [margin] * mask.ndim if np.isscalar(margin) else list(margin)
    if len(margins) != mask.ndim:
        raise ValueError(f"margin needs 1 or {mask.ndim} values")
    if any(int(m) < 0 for m in margins):
        raise ValueError("margin must be >= 0")
    nonzero = np.nonzero(mask)
    if len(nonzero[0]) == 0:
        raise ValueError("mask is empty (no lung voxels found)")
    return tuple(
        slice(max(int(idx.min()) - int(m), 0), min(int(idx.max()) + int(m) + 1, size))
        for idx, size, m in zip(nonzero, mask.shape, margins, strict=True)
    )


def crop_to_mask(
    volume: np.ndarray, mask: np.ndarray, *, margin: int | Sequence[int] = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Crop ``volume`` and ``mask`` to the mask's bounding box (+ ``margin`` voxels)."""
    if volume.shape != mask.shape:
        raise ValueError(f"volume {volume.shape} and mask {mask.shape} shapes differ")
    box = mask_bbox(mask, margin)
    return volume[box].copy(), mask[box].copy()


def fill_outside_mask(volume: np.ndarray, mask: np.ndarray, value: float) -> np.ndarray:
    """Copy of ``volume`` with every voxel outside ``mask`` set to ``value``."""
    if volume.shape != mask.shape:
        raise ValueError(f"volume {volume.shape} and mask {mask.shape} shapes differ")
    return np.where(mask.astype(bool), volume, np.asarray(value, dtype=volume.dtype))


def cube_padding(shape: Sequence[int]) -> list[tuple[int, int]]:
    """``(before, after)`` per axis to pad ``shape`` to a cube (centred; odd remainder
    at the end)."""
    side = max(shape)
    return [((side - n) // 2, side - n - (side - n) // 2) for n in shape]


def pad_to_cube(volume: np.ndarray, value: float) -> np.ndarray:
    """Pad every axis (centred; odd remainder at the end) to the longest axis length."""
    return np.pad(volume, cube_padding(volume.shape), mode="constant", constant_values=value)


def resize_volume(volume: np.ndarray, shape: Sequence[int]) -> np.ndarray:
    """Resize a 3D volume to exactly ``shape`` (z, y, x); returns float32.

    Pure downsampling uses area averaging (anti-aliased); otherwise trilinear.
    """
    import torch
    import torch.nn.functional as F

    if volume.ndim != 3 or len(shape) != 3:
        raise ValueError("resize_volume expects a 3D volume and a 3-value shape")
    if any(int(s) < 1 for s in shape):
        raise ValueError("target shape values must be >= 1")
    size = tuple(int(s) for s in shape)
    x = torch.from_numpy(np.ascontiguousarray(volume, dtype=np.float32))[None, None]
    if all(t <= s for t, s in zip(size, volume.shape, strict=True)):
        out = F.interpolate(x, size=size, mode="area")
    else:
        out = F.interpolate(x, size=size, mode="trilinear", align_corners=False)
    return out[0, 0].numpy()


# --- settings --------------------------------------------------------------------------


def check_preprocess_config(pcfg: Mapping[str, Any]) -> tuple[float, float]:
    """Validate the ``preprocess`` section; return the HU window."""
    window = pcfg.get("hu_window") or [None, None]
    if len(window) != 2 or None in window:
        raise ValueError(
            "preprocess.hu_window is not set. Choose it from a published CT preprocessing "
            "protocol and cite that source in configs/ct.yaml (CLAUDE.md rule)."
        )
    hu_min, hu_max = float(window[0]), float(window[1])
    if not hu_min < hu_max:
        raise ValueError("preprocess.hu_window must be [low, high] with low < high")
    spacing = pcfg.get("target_spacing_mm") or []
    if len(spacing) != 3 or any(float(s) <= 0 for s in spacing):
        raise ValueError("preprocess.target_spacing_mm needs 3 positive values (x, y, z) in mm")
    if len(pcfg.get("output_shape") or []) != 3:
        raise ValueError("preprocess.output_shape needs 3 values (z, y, x)")
    if "crop_margin_mm" in pcfg and "crop_margin_vox" in pcfg:
        raise ValueError("Set preprocess.crop_margin_mm or crop_margin_vox, not both")
    margin = pcfg.get("crop_margin_mm", pcfg.get("crop_margin_vox", 0))
    if margin is None or float(margin) < 0:
        raise ValueError("preprocess.crop_margin_mm must be >= 0")
    if pcfg.get("lung_mask_method", "lungmask") not in METHODS:
        raise ValueError(f"preprocess.lung_mask_method must be one of {METHODS}")
    if pcfg.get("lung_mask_fallback") not in FALLBACKS:
        raise ValueError(f"preprocess.lung_mask_fallback must be one of {FALLBACKS}")
    if pcfg.get("cache_dtype", "float32") not in CACHE_DTYPES:
        raise ValueError(f"preprocess.cache_dtype must be one of {CACHE_DTYPES}")
    return hu_min, hu_max


def margin_voxels(pcfg: Mapping[str, Any], spacing_xyz: Sequence[float]) -> tuple[int, ...]:
    """Crop margin in whole voxels per array axis (z, y, x).

    ``crop_margin_mm`` is rounded up per axis (at least that many mm on every side);
    ``crop_margin_vox`` (older configs) is used as is on every axis.
    """
    if "crop_margin_mm" in pcfg:
        mm = float(pcfg["crop_margin_mm"])
        return tuple(math.ceil(mm / float(s) - 1e-9) for s in spacing_xyz)[::-1]
    vox = int(pcfg.get("crop_margin_vox", 0))
    return (vox, vox, vox)


# --- one scan --------------------------------------------------------------------------


@dataclass
class PreprocessedScan:
    volume: np.ndarray  # (z, y, x) float32 in [0, 1], cropped, on the resampled grid
    mask: np.ndarray | None  # (z, y, x) uint8 lung mask on the same grid (None: no mask)
    network_input: np.ndarray  # (z, y, x) float32, preprocess.output_shape
    meta: dict[str, Any]  # sidecar contents: geometry, crop, segmentation, provenance


def segment_scan(
    image: sitk.Image,
    pcfg: Mapping[str, Any],
    segmenter: Segmenter | None,
    *,
    unavailable: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Lung labels ``(z, y, x)`` on the original grid, and how they were made.

    With ``lung_mask_fallback: threshold``, a lungmask error, a missing segmenter
    (``unavailable`` says why) or an empty lungmask result fall back to
    :func:`lungrisk.ct.segment.threshold_lung_mask`.
    """
    method = pcfg.get("lung_mask_method", "lungmask")
    fallback = pcfg.get("lung_mask_fallback")
    info: dict[str, Any] = {"method": method, "fallback_reason": None}
    if method == "lungmask":
        info["model"] = pcfg.get("lungmask_model", "R231")
    expected = image.GetSize()[::-1]

    if method == "threshold":
        labels = threshold_lung_mask(image, floor_hu=HU_AIR)
    else:
        reason = None
        if segmenter is None:
            if fallback is None:
                why = f" ({unavailable})" if unavailable else ""
                raise ValueError(f"preprocess.lung_mask is true but no segmenter was given{why}")
            reason = unavailable or "no lungmask segmenter was given"
        else:
            try:
                labels = np.asarray(segmenter(image))
            except Exception as exc:
                if fallback is None:
                    raise
                reason = f"lungmask failed ({type(exc).__name__})"
            else:
                if labels.shape != expected:
                    raise ValueError(f"segmenter returned {labels.shape}, expected {expected}")
                if not (labels > 0).any():
                    if fallback is None:
                        raise ValueError("lung mask is empty (lungmask found no lung voxels)")
                    reason = "lungmask found no lung voxels"
        if reason is not None:
            labels = threshold_lung_mask(image, floor_hu=HU_AIR)
            info.update(method="threshold", fallback_reason=reason)
    if labels.shape != expected:
        raise ValueError(f"lung mask has shape {labels.shape}, expected {expected}")
    if not (labels > 0).any():
        raise ValueError("mask is empty (no lung voxels found)")
    return labels, info


def preprocess_ct(
    image: sitk.Image,
    pcfg: Mapping[str, Any],
    *,
    segmenter: Segmenter | None = None,
    unavailable: str | None = None,
) -> PreprocessedScan:
    """Run the pipeline of the module docstring on one HU image. ``image`` is not changed."""
    hu_min, hu_max = check_preprocess_config(pcfg)
    if image.GetDimension() != 3:
        raise ValueError(f"Expected a 3D CT image, got {image.GetDimension()}D")
    image, n_patient_tags = strip_metadata(image)
    spacing = [float(s) for s in pcfg["target_spacing_mm"]]
    use_mask = bool(pcfg.get("lung_mask", True))
    original = ImageGeometry.from_image(image)

    segmentation: dict[str, Any] = {"method": "none"}
    if use_mask:
        labels, segmentation = segment_scan(image, pcfg, segmenter, unavailable=unavailable)
        mask_img = sitk.GetImageFromArray((labels > 0).astype(np.uint8))
        mask_img.CopyInformation(image)

    resampled_img = resample_to_spacing(image, spacing)
    resampled = ImageGeometry.from_image(resampled_img)
    volume = to_array(resampled_img).astype(np.float32)
    mask, start_zyx, margin_zyx = None, (0, 0, 0), (0, 0, 0)
    if use_mask:
        mask = to_array(
            resample_to_spacing(mask_img, spacing, interpolator="nearest", default_value=0)
        ).astype(np.uint8)
        margin_zyx = margin_voxels(pcfg, resampled.spacing)
        box = mask_bbox(mask, margin_zyx)
        volume, mask = volume[box].copy(), mask[box].copy()
        start_zyx = tuple(int(s.start) for s in box)
        if pcfg.get("mask_outside_lungs", False):
            volume = fill_outside_mask(volume, mask, hu_min)
        segmentation["lung_voxels"] = int(mask.sum())

    offset_xyz = start_zyx[::-1]
    cropped = ImageGeometry(
        origin=tuple(float(v) for v in resampled.voxel_to_world(offset_xyz)),
        spacing=resampled.spacing,
        direction=resampled.direction,
        size=tuple(int(n) for n in volume.shape[::-1]),
    )
    volume = window_and_scale(volume, hu_min, hu_max)
    padding = cube_padding(volume.shape) if pcfg.get("keep_aspect", True) else [(0, 0)] * 3
    padded = np.pad(volume, padding, mode="constant", constant_values=0.0)  # 0 == hu_min
    network_input = resize_volume(padded, pcfg["output_shape"])

    meta = {
        "original": geometry_to_dict(original),
        "resampled": geometry_to_dict(resampled),
        "crop": {
            "offset_xyz": list(offset_xyz),
            "size_xyz": list(cropped.size),
            "margin_vox_xyz": list(margin_zyx[::-1]),
            "margin_mm": pcfg.get("crop_margin_mm"),
        },
        "volume": {
            **geometry_to_dict(cropped),
            "hu_window": [hu_min, hu_max],
            "scale": "(clip(HU, low, high) - low) / (high - low)",
        },
        "segmentation": segmentation,
        "network_input": {
            "shape_zyx": [int(s) for s in pcfg["output_shape"]],
            "pad_before_zyx": [int(p[0]) for p in padding],
            "padded_shape_zyx": [int(n) for n in padded.shape],
        },
        "deidentification": {"metadata_removed": True, "patient_tags_removed": n_patient_tags},
    }
    return PreprocessedScan(volume=volume, mask=mask, network_input=network_input, meta=meta)


def preprocess_scan(
    image: sitk.Image, pcfg: Mapping[str, Any], *, segmenter: Segmenter | None
) -> np.ndarray:
    """HU scan -> the network input, float32 (z, y, x) of shape ``output_shape``.

    What Stage 2 training saw and what the API scores (:func:`preprocess_ct` without
    the cache).
    """
    return preprocess_ct(image, pcfg, segmenter=segmenter).network_input


def make_segmenter(pcfg: Mapping[str, Any]) -> tuple[Segmenter | None, str | None]:
    """The lungmask segmenter the settings need, or ``(None, reason)``.

    When it cannot be loaded (package missing, no weights offline) and
    ``lung_mask_fallback`` is set, scans use the threshold method; otherwise it raises.
    """
    if not pcfg.get("lung_mask", True) or pcfg.get("lung_mask_method", "lungmask") != "lungmask":
        return None, None
    try:
        return (
            make_lung_segmenter(
                model=pcfg.get("lungmask_model", "R231"), force_cpu=pcfg.get("force_cpu", False)
            ),
            None,
        )
    except Exception as exc:
        if pcfg.get("lung_mask_fallback") is None:
            raise
        logger.warning(
            "lungmask unavailable (%s); using the threshold fallback", type(exc).__name__
        )
        return None, f"lungmask unavailable ({type(exc).__name__})"


# --- many scans, in parallel -----------------------------------------------------------


@dataclass(frozen=True)
class ScanJob:
    scan_id: str  # LUNA16 seriesuid (file stem), a DICOM folder relative path, a patient
    path: str


RESULT_COLUMNS = ["scan_id", "key", "status", "segmentation", "error"]
_WORKER: dict[str, Any] = {}


def discover_scans(folder: str | Path) -> list[ScanJob]:
    """Scan files (by stem) and single-series DICOM folders (by relative path) under
    ``folder``, sorted by ID."""
    root = Path(folder)
    jobs = [ScanJob(scan_id, str(path)) for scan_id, path in scan_index(root).items()]
    jobs += [
        ScanJob(d.relative_to(root).as_posix() if d != root else ".", str(d))
        for d in find_dicom_folders(root)
    ]
    ids = [j.scan_id for j in jobs]
    if len(set(ids)) != len(ids):
        raise ValueError("Two scans under the input folder share an ID")
    return sorted(jobs, key=lambda j: j.scan_id)


def _init_worker(pcfg: dict[str, Any], torch_threads: int | None) -> None:
    if torch_threads:
        import torch

        torch.set_num_threads(torch_threads)
    segmenter, note = make_segmenter(pcfg)
    _WORKER.update(segmenter=segmenter, unavailable=note)


def _process(job: ScanJob, key: str, out_dir: str, pcfg: dict[str, Any], digest: str) -> dict:
    result = {"scan_id": job.scan_id, "key": key, "segmentation": None, "error": None}
    try:
        identifiers = source_identifiers(job.path)
        scan = preprocess_ct(
            read_ct(job.path),
            pcfg,
            segmenter=_WORKER.get("segmenter"),
            unavailable=_WORKER.get("unavailable"),
        )
        write_scan_cache(
            out_dir,
            key,
            scan,
            settings_sha256=digest,
            dtype=pcfg.get("cache_dtype", "float32"),
            identifiers=identifiers,
        )
    except Exception as exc:  # one bad scan never stops the run; every failure is recorded
        return {**result, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    return {**result, "status": "processed", "segmentation": scan.meta["segmentation"]["method"]}


def run_preprocessing(
    jobs: Sequence[ScanJob],
    out_dir: str | Path,
    pcfg: Mapping[str, Any],
    *,
    workers: int = 1,
    force: bool = False,
    segmenter: Segmenter | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """Preprocess and cache ``jobs``; skip scans already cached with these settings.

    ``workers > 1`` uses that many processes (spawned; each loads lungmask once and
    gets ``cpu_count // workers`` torch threads). ``segmenter`` replaces lungmask (tests;
    one process only). Returns one row per job: ``scan_id, key, status`` (``processed``,
    ``cached`` or ``failed``), ``segmentation`` (method used) and ``error``.
    """
    pcfg = dict(pcfg)
    check_preprocess_config(pcfg)
    if workers < 1:
        raise ValueError("workers must be >= 1")
    if segmenter is not None and workers > 1:
        raise ValueError("A custom segmenter only works with workers=1")
    out = str(out_dir)
    digest = settings_digest(pcfg)
    keys = [cache_key(j.path) for j in jobs]
    if len(set(keys)) != len(keys):
        raise ValueError("Two jobs point at the same scan")

    results: dict[int, dict] = {}
    todo = []
    for i, (job, key) in enumerate(zip(jobs, keys, strict=True)):
        if not force and is_cached(out, key, digest):
            method = read_sidecar(sidecar_path(out, key))["segmentation"]["method"]
            results[i] = {
                "scan_id": job.scan_id,
                "key": key,
                "status": "cached",
                "segmentation": method,
                "error": None,
            }
        else:
            todo.append(i)
    logger.info("%d scan(s) to process, %d already cached", len(todo), len(results))

    def done(i: int, row: dict) -> None:
        results[i] = row
        if row["status"] == "failed":
            logger.warning("Scan %d/%d failed: %s", i + 1, len(jobs), row["error"].split(":")[0])
        if progress is not None:
            progress(len(results), len(jobs))

    if todo and workers == 1:
        if segmenter is not None:
            _WORKER.update(segmenter=segmenter, unavailable=None)
        else:
            _init_worker(pcfg, None)
        try:
            for i in todo:
                done(i, _process(jobs[i], keys[i], out, pcfg, digest))
        finally:
            _WORKER.clear()
    elif todo:
        threads = max(1, (os.cpu_count() or 1) // workers)
        with ProcessPoolExecutor(
            max_workers=min(workers, len(todo)),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
            initargs=(pcfg, threads),
        ) as pool:
            futures = {pool.submit(_process, jobs[i], keys[i], out, pcfg, digest): i for i in todo}
            for future in as_completed(futures):
                done(futures[future], future.result())

    return pd.DataFrame([results[i] for i in range(len(jobs))], columns=RESULT_COLUMNS)


def write_run_outputs(out_dir: str | Path, results: pd.DataFrame, pcfg: Mapping[str, Any]) -> None:
    """``index.csv`` (cached scans: scan_id, key, segmentation), ``failures.csv`` and
    ``preprocess.yaml`` in ``out_dir``. Local files (gitignored with data/)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ok = results[results["status"] != "failed"]
    ok[["scan_id", "key", "status", "segmentation"]].to_csv(out / INDEX_FILE, index=False)
    results.loc[results["status"] == "failed", ["scan_id", "error"]].to_csv(
        out / FAILURES_FILE, index=False
    )
    (out / SETTINGS_FILE).write_text(yaml.safe_dump(dict(pcfg), sort_keys=True), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess every CT scan in a folder and cache it (.npy + JSON sidecar)."
    )
    parser.add_argument("--input", required=True, help="folder of scan files / DICOM series")
    parser.add_argument("--output", required=True, help="cache folder (under data/)")
    parser.add_argument("--config", default="configs/ct.yaml", help="config with `preprocess`")
    parser.add_argument("--workers", type=int, default=1, help="parallel processes")
    parser.add_argument("--force", action="store_true", help="redo scans already cached")
    parser.add_argument("--limit", type=int, default=None, help="only the first N scans")
    args = parser.parse_args(argv)

    pcfg = load_config(args.config)["preprocess"]
    check_preprocess_config(pcfg)  # fail before looking at any scan
    jobs = discover_scans(args.input)[: args.limit]
    if not jobs:
        raise FileNotFoundError(f"No scans found under {args.input}")
    results = run_preprocessing(jobs, args.output, pcfg, workers=args.workers, force=args.force)
    write_run_outputs(args.output, results, pcfg)
    counts = results["status"].value_counts()
    print(
        f"{counts.get('processed', 0)} processed, {counts.get('cached', 0)} already cached "
        f"(skipped), {counts.get('failed', 0)} failed; cache: {args.output}"
    )
    if counts.get("failed", 0) == len(results):
        raise RuntimeError(f"Every scan failed; see {Path(args.output) / FAILURES_FILE}")


if __name__ == "__main__":
    main()
