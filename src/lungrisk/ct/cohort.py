"""Preprocess every CT scan in the Stage 2 manifest once and cache the result.

    python -m lungrisk.ct.cohort --config configs/ct.yaml --workers 4
    # or: make preprocess-ct CT_WORKERS=4

Input manifest (``data.ct_manifest``): one row per patient with ``data.patient_col``,
``data.label_col`` (0/1) and ``data.path_col`` (a scan file or a single-series DICOM
folder; relative paths are resolved against the manifest's folder).

The scans go through :func:`lungrisk.ct.preprocess.run_preprocessing` (the same
pipeline and cache as the folder CLI; scans cached with the same settings are skipped).
Output (``data.processed_dir``, gitignored with the rest of data/):
    scans/<key>.npy, _mask.npy, _input.npy, .json   see lungrisk.ct.cache
    manifest.csv      patient, label, volume_path (the network input), key
    failures.csv      scans that could not be processed, with the error
    preprocess.yaml   the preprocess settings used; training checks it matches
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from lungrisk.common.config import load_config
from lungrisk.common.log import get_logger
from lungrisk.common.tables import read_table
from lungrisk.common.validation import check_patient_table
from lungrisk.ct.cache import FAILURES_FILE, SCANS_DIR, SETTINGS_FILE
from lungrisk.ct.preprocess import ScanJob, check_preprocess_config, run_preprocessing
from lungrisk.ct.segment import Segmenter

logger = get_logger(__name__)

PROCESSED_MANIFEST = "manifest.csv"
VOLUME_COL = "volume_path"
KEY_COL = "key"
__all__ = [
    "FAILURES_FILE",
    "KEY_COL",
    "PROCESSED_MANIFEST",
    "SETTINGS_FILE",
    "VOLUME_COL",
    "check_preprocess_config",
    "load_ct_manifest",
    "preprocess_cohort",
]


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


def preprocess_cohort(
    cfg: dict[str, Any],
    *,
    segmenter: Segmenter | None = None,
    workers: int = 1,
    force: bool = False,
) -> pd.DataFrame:
    """Preprocess all scans in the manifest; return the processed manifest.

    ``segmenter`` replaces lungmask (tests; ``workers=1`` only).
    """
    pcfg, data = cfg["preprocess"], cfg["data"]
    check_preprocess_config(pcfg)  # fail before touching any scan
    patient_col, label_col, path_col = data["patient_col"], data["label_col"], data["path_col"]
    manifest = load_ct_manifest(cfg)
    out_dir = Path(data["processed_dir"])

    jobs = [ScanJob(str(r[patient_col]), r[path_col]) for r in manifest.to_dict("records")]
    results = run_preprocessing(
        jobs, out_dir, pcfg, workers=workers, force=force, segmenter=segmenter
    )
    failed = (results["status"] == "failed").to_numpy()
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {patient_col: manifest.loc[failed, patient_col], "error": results.loc[failed, "error"]}
    ).to_csv(out_dir / FAILURES_FILE, index=False)
    if failed.all():
        raise RuntimeError(f"All {len(manifest)} scans failed; see {out_dir / FAILURES_FILE}")
    ok = ~failed
    processed = pd.DataFrame(
        {
            patient_col: manifest.loc[ok, patient_col].to_numpy(),
            label_col: manifest.loc[ok, label_col].to_numpy(),
            VOLUME_COL: [
                str(out_dir / SCANS_DIR / f"{k}_input.npy") for k in results.loc[ok, "key"]
            ],
            KEY_COL: results.loc[ok, "key"].to_numpy(),
        }
    )
    processed.to_csv(out_dir / PROCESSED_MANIFEST, index=False)
    (out_dir / SETTINGS_FILE).write_text(yaml.safe_dump(pcfg, sort_keys=True), encoding="utf-8")
    counts = results["status"].value_counts()
    logger.info(
        "CT cache %s: %d processed, %d already cached, %d failed",
        out_dir,
        counts.get("processed", 0),
        counts.get("cached", 0),
        counts.get("failed", 0),
    )
    return processed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Preprocess and cache the Stage 2 CT scans.")
    parser.add_argument("--config", default="configs/ct.yaml", help="YAML config path")
    parser.add_argument("--workers", type=int, default=1, help="parallel processes")
    parser.add_argument("--force", action="store_true", help="redo scans already cached")
    args = parser.parse_args(argv)
    processed = preprocess_cohort(load_config(args.config), workers=args.workers, force=args.force)
    print(f"Preprocessed {len(processed)} scans")


if __name__ == "__main__":
    main()
