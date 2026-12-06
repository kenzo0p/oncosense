"""Preprocess every CT scan in the manifest once and cache the result.

    python -m lungrisk.ct.cohort --config configs/ct.yaml   # or: make preprocess-ct

Input manifest (``data.ct_manifest``): one row per patient with ``data.patient_col``,
``data.label_col`` (0/1) and ``data.path_col`` (a scan file or a single-series DICOM
folder; relative paths are resolved against the manifest's folder).

Output (``data.processed_dir``, gitignored with the rest of data/):
    volumes/vol_000000.npy ...   float32 (z, y, x) arrays in [0, 1], shape output_shape
    manifest.csv                 patient, label, volume_path
    failures.csv                 scans that could not be processed, with the error
    preprocess.yaml              the preprocess settings used; training checks it matches
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk
import yaml

from lungrisk.common.config import load_config
from lungrisk.common.log import get_logger
from lungrisk.common.tables import read_table
from lungrisk.common.validation import check_patient_table
from lungrisk.ct.io import read_ct, to_array
from lungrisk.ct.preprocess import (
    crop_to_mask,
    fill_outside_mask,
    pad_to_cube,
    resample_to_spacing,
    resize_volume,
    window_and_scale,
)
from lungrisk.ct.segment import Segmenter, make_lung_segmenter

logger = get_logger(__name__)

PROCESSED_MANIFEST = "manifest.csv"
FAILURES_FILE = "failures.csv"
SETTINGS_FILE = "preprocess.yaml"
VOLUME_COL = "volume_path"


def check_preprocess_config(pcfg: dict[str, Any]) -> tuple[float, float]:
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
    if len(pcfg.get("target_spacing_mm") or []) != 3:
        raise ValueError("preprocess.target_spacing_mm needs 3 values (x, y, z) in mm")
    if len(pcfg.get("output_shape") or []) != 3:
        raise ValueError("preprocess.output_shape needs 3 values (z, y, x)")
    return hu_min, hu_max


def preprocess_scan(
    image: sitk.Image, pcfg: dict[str, Any], *, segmenter: Segmenter | None
) -> np.ndarray:
    """HU scan -> float32 (z, y, x) volume in [0, 1] of shape ``pcfg['output_shape']``.

    Steps: lung mask (original geometry) -> resample image (linear) and mask (nearest)
    -> crop to lungs (+margin) -> optional fill outside lungs -> HU window -> pad to cube
    (if keep_aspect) -> resize.
    """
    hu_min, hu_max = check_preprocess_config(pcfg)
    spacing = [float(s) for s in pcfg["target_spacing_mm"]]
    use_mask = pcfg.get("lung_mask", True)

    if use_mask:
        if segmenter is None:
            raise ValueError("preprocess.lung_mask is true but no segmenter was given")
        labels = np.asarray(segmenter(image))
        if labels.shape != image.GetSize()[::-1]:
            raise ValueError(f"segmenter returned {labels.shape}, expected {image.GetSize()[::-1]}")
        mask_img = sitk.GetImageFromArray((labels > 0).astype(np.uint8))
        mask_img.CopyInformation(image)

    volume = to_array(resample_to_spacing(image, spacing)).astype(np.float32)
    if use_mask:
        mask = to_array(
            resample_to_spacing(mask_img, spacing, interpolator="nearest", default_value=0)
        ).astype(bool)
        volume, mask = crop_to_mask(volume, mask, margin=int(pcfg.get("crop_margin_vox", 0)))
        if pcfg.get("mask_outside_lungs", False):
            volume = fill_outside_mask(volume, mask, hu_min)

    volume = window_and_scale(volume, hu_min, hu_max)
    if pcfg.get("keep_aspect", True):
        volume = pad_to_cube(volume, 0.0)  # 0.0 == hu_min after windowing
    return resize_volume(volume, pcfg["output_shape"])


def load_ct_manifest(cfg: dict[str, Any]) -> pd.DataFrame:
    """Read and validate the raw CT manifest; resolve scan paths."""
    data = cfg["data"]
    path = Path(data["ct_manifest"])
    if not path.is_file():
        raise FileNotFoundError(
            f"CT manifest not found at {path}. Create it (patient, label, scan path per row) "
            "and set data.ct_manifest in configs/ct.yaml."
        )
    manifest = read_table(path, patient_col=data["patient_col"])
    patient_col, label_col, path_col = data["patient_col"], data["label_col"], data["path_col"]
    check_patient_table(manifest, patient_col=patient_col, label_col=label_col, table="CT manifest")
    if path_col not in manifest.columns or manifest[path_col].isna().any():
        raise ValueError(f"CT manifest needs a complete '{path_col}' column")
    manifest[path_col] = [
        str(p if Path(p).is_absolute() else (path.parent / p)) for p in manifest[path_col]
    ]
    manifest[label_col] = manifest[label_col].astype(int)
    return manifest


def preprocess_cohort(cfg: dict[str, Any], *, segmenter: Segmenter | None = None) -> pd.DataFrame:
    """Preprocess all scans in the manifest; return the processed manifest."""
    pcfg, data = cfg["preprocess"], cfg["data"]
    check_preprocess_config(pcfg)  # fail before touching any scan
    patient_col, label_col, path_col = data["patient_col"], data["label_col"], data["path_col"]
    manifest = load_ct_manifest(cfg)

    if segmenter is None and pcfg.get("lung_mask", True):
        segmenter = make_lung_segmenter(
            model=pcfg.get("lungmask_model", "R231"), force_cpu=pcfg.get("force_cpu", False)
        )

    out_dir = Path(data["processed_dir"])
    vol_dir = out_dir / "volumes"
    vol_dir.mkdir(parents=True, exist_ok=True)

    done, failures = [], []
    for i, record in enumerate(manifest.to_dict("records")):
        patient = record[patient_col]
        try:
            volume = preprocess_scan(read_ct(record[path_col]), pcfg, segmenter=segmenter)
        except Exception as exc:  # keep going; every failure is recorded
            failures.append({patient_col: patient, "error": f"{type(exc).__name__}: {exc}"})
            logger.warning("Scan %d/%d failed: %s", i + 1, len(manifest), type(exc).__name__)
            continue
        vol_path = vol_dir / f"vol_{i:06d}.npy"
        np.save(vol_path, volume.astype(np.float32))
        done.append({patient_col: patient, label_col: record[label_col], VOLUME_COL: str(vol_path)})
        logger.info("Preprocessed scan %d/%d", i + 1, len(manifest))

    pd.DataFrame(failures, columns=[patient_col, "error"]).to_csv(
        out_dir / FAILURES_FILE, index=False
    )
    if not done:
        raise RuntimeError(f"All {len(manifest)} scans failed; see {out_dir / FAILURES_FILE}")
    processed = pd.DataFrame(done)
    processed.to_csv(out_dir / PROCESSED_MANIFEST, index=False)
    (out_dir / SETTINGS_FILE).write_text(yaml.safe_dump(pcfg, sort_keys=True), encoding="utf-8")
    logger.info("Preprocessed %d scans (%d failed) into %s", len(processed), len(failures), out_dir)
    return processed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Preprocess and cache CT volumes.")
    parser.add_argument("--config", default="configs/ct.yaml", help="YAML config path")
    args = parser.parse_args(argv)
    processed = preprocess_cohort(load_config(args.config))
    print(f"Preprocessed {len(processed)} scans")


if __name__ == "__main__":
    main()
