"""Annotation tables of the public lung CT datasets (tables only; scans: ``lungrisk.ct.io``).

LUNA16 (Setio AAA, Traverso A, de Bel T, et al. Validation, comparison, and combination
of algorithms for automatic detection of pulmonary nodules in computed tomography
images: The LUNA16 challenge. Med Image Anal. 2017;42:1-13.
doi:10.1016/j.media.2017.06.015), https://luna16.grand-challenge.org/Data/

* ``annotations.csv``: ``seriesuid, coordX, coordY, coordZ, diameter_mm``; one row per
  nodule, centre in world coordinates (mm).
* ``candidates_V2.csv``: ``seriesuid, coordX, coordY, coordZ, class``; candidate
  locations in world coordinates (mm); ``class`` 1 = nodule, 0 = not a nodule. This
  is NOT a malignancy label.
* LUNA16 files carry no patient ID (scans are identified by ``seriesuid``); the source
  LIDC-IDRI patient of each series is needed before any patient-level split.

LUNA25 (public training and development data, Zenodo doi:10.5281/zenodo.14673658,
CC BY-NC 4.0; images doi:10.5281/zenodo.14223624), built from NLST:

* ``LUNA25_Public_Training_Development_Data.csv`` with header ``PatientID,
  SeriesInstanceUID, StudyDate, CoordX, CoordY, CoordZ, LesionID, AnnotationID,
  NoduleID, label, Age_at_StudyDate, Gender`` (checked against the published file).
* The record states 2120 patients, 4069 scans, 555 malignant and 5608 benign nodules.
  ``label`` 1 = malignant is inferred from those counts (no data dictionary was found):
  ``notebooks/01_data_audit.ipynb`` checks it against the real file.
* Coordinates are taken to be world mm like LUNA16 (not documented); the audit checks
  that they fall inside their scans.

IDs (series UIDs, patient IDs, dates) are always read as text. Tests in
``tests/test_datasets.py``; synthetic data only.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

# --- LUNA16 ---------------------------------------------------------------------------

LUNA16_SERIES_COL = "seriesuid"
LUNA16_COORD_COLS = ("coordX", "coordY", "coordZ")
LUNA16_ANNOTATION_COLS = (LUNA16_SERIES_COL, *LUNA16_COORD_COLS, "diameter_mm")
LUNA16_CANDIDATE_COLS = (LUNA16_SERIES_COL, *LUNA16_COORD_COLS, "class")

# --- LUNA25 ---------------------------------------------------------------------------

LUNA25_PATIENT_COL = "PatientID"
LUNA25_SERIES_COL = "SeriesInstanceUID"
LUNA25_COORD_COLS = ("CoordX", "CoordY", "CoordZ")
LUNA25_LABEL_COL = "label"
LUNA25_COLS = (
    LUNA25_PATIENT_COL,
    LUNA25_SERIES_COL,
    "StudyDate",
    *LUNA25_COORD_COLS,
    "LesionID",
    "AnnotationID",
    "NoduleID",
    LUNA25_LABEL_COL,
    "Age_at_StudyDate",
    "Gender",
)
LUNA25_TEXT_COLS = (LUNA25_PATIENT_COL, LUNA25_SERIES_COL, "StudyDate", "AnnotationID", "NoduleID")


def _read_csv(path: str | Path, text_cols: Sequence[str]) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found")
    return pd.read_csv(path, dtype={c: str for c in text_cols})


def _require(df: pd.DataFrame, cols: Sequence[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"{name}: columns missing {missing}; found {list(df.columns)}")


def _finite(df: pd.DataFrame, cols: Sequence[str], name: str) -> None:
    for col in cols:
        values = pd.to_numeric(df[col], errors="coerce")
        bad = values.isna() | ~np.isfinite(values.to_numpy(dtype=float, na_value=np.nan))
        if bad.any():
            raise ValueError(f"{name}: {int(bad.sum())} row(s) with a missing or non-numeric {col}")


def _no_missing_ids(df: pd.DataFrame, col: str, name: str) -> None:
    if df[col].isna().any():
        raise ValueError(f"{name}: {int(df[col].isna().sum())} row(s) without a {col}")


def _binary(df: pd.DataFrame, col: str, name: str) -> pd.Series:
    values = pd.to_numeric(df[col], errors="coerce")
    if values.isna().any() or not values.isin([0, 1]).all():
        raise ValueError(f"{name}: '{col}' must be 0 or 1 in every row")
    return values.astype(int)


def load_luna16_annotations(path: str | Path) -> pd.DataFrame:
    """LUNA16 ``annotations.csv``: one row per nodule (world mm centre, diameter mm)."""
    name = Path(path).name
    df = _read_csv(path, [LUNA16_SERIES_COL])
    _require(df, LUNA16_ANNOTATION_COLS, name)
    _no_missing_ids(df, LUNA16_SERIES_COL, name)
    _finite(df, [*LUNA16_COORD_COLS, "diameter_mm"], name)
    out = df.astype({c: float for c in (*LUNA16_COORD_COLS, "diameter_mm")})
    if (out["diameter_mm"] <= 0).any():
        raise ValueError(f"{name}: diameter_mm must be positive")
    return out


def load_luna16_candidates(path: str | Path) -> pd.DataFrame:
    """LUNA16 ``candidates.csv`` / ``candidates_V2.csv`` (``class``: 1 nodule, 0 not)."""
    name = Path(path).name
    df = _read_csv(path, [LUNA16_SERIES_COL])
    _require(df, LUNA16_CANDIDATE_COLS, name)
    _no_missing_ids(df, LUNA16_SERIES_COL, name)
    _finite(df, LUNA16_COORD_COLS, name)
    out = df.astype({c: float for c in LUNA16_COORD_COLS})
    out["class"] = _binary(df, "class", name)
    return out


def load_luna25_table(path: str | Path) -> pd.DataFrame:
    """LUNA25 annotation CSV: one row per nodule per scan (see the module docstring).

    Checks the documented columns are present, IDs are complete, coordinates are numbers
    and ``label`` is 0/1. Other columns are kept as read (inspect them with
    :func:`lungrisk.common.tables.schema_summary`).
    """
    name = Path(path).name
    df = _read_csv(path, LUNA25_TEXT_COLS)
    _require(df, LUNA25_COLS, name)
    for col in (LUNA25_PATIENT_COL, LUNA25_SERIES_COL, "NoduleID"):
        _no_missing_ids(df, col, name)
    _finite(df, LUNA25_COORD_COLS, name)
    out = df.astype({c: float for c in LUNA25_COORD_COLS})
    out[LUNA25_LABEL_COL] = _binary(df, LUNA25_LABEL_COL, name)
    return out


# --- counts (aggregates only) ---------------------------------------------------------


def luna16_counts(
    annotations: pd.DataFrame | None, candidates: pd.DataFrame | None
) -> dict[str, int]:
    """Scan / nodule / candidate counts of the LUNA16 tables (no patient IDs in LUNA16)."""
    out: dict[str, int] = {}
    if annotations is not None:
        out["nodules"] = len(annotations)
        out["scans_with_nodules"] = int(annotations[LUNA16_SERIES_COL].nunique())
    if candidates is not None:
        out["candidates"] = len(candidates)
        out["candidate_scans"] = int(candidates[LUNA16_SERIES_COL].nunique())
        out["candidates_nodule"] = int((candidates["class"] == 1).sum())
        out["candidates_not_nodule"] = int((candidates["class"] == 0).sum())
    return out


def luna25_counts(df: pd.DataFrame) -> dict[str, int]:
    """Patients, scans, nodules and labels of the LUNA25 table, plus integrity checks.

    * ``series_in_several_patients``: scans listed under more than one PatientID (would
      break a patient-level split; expected 0).
    * ``nodules_with_mixed_labels``: NoduleIDs whose ``label`` differs between rows.
    """
    label = df[LUNA25_LABEL_COL]
    per_patient = df.groupby(LUNA25_PATIENT_COL)[LUNA25_LABEL_COL].max()
    patients_per_series = df.groupby(LUNA25_SERIES_COL)[LUNA25_PATIENT_COL].nunique()
    labels_per_nodule = df.groupby("NoduleID")[LUNA25_LABEL_COL].nunique()
    return {
        "rows": len(df),
        "patients": int(df[LUNA25_PATIENT_COL].nunique()),
        "scans": int(df[LUNA25_SERIES_COL].nunique()),
        "studies": int(df[[LUNA25_PATIENT_COL, "StudyDate"]].drop_duplicates().shape[0]),
        "nodules": int(df["NoduleID"].nunique()),
        "rows_label_1": int((label == 1).sum()),
        "rows_label_0": int((label == 0).sum()),
        "patients_with_label_1": int((per_patient == 1).sum()),
        "patients_only_label_0": int((per_patient == 0).sum()),
        "series_in_several_patients": int((patients_per_series > 1).sum()),
        "nodules_with_mixed_labels": int((labels_per_nodule > 1).sum()),
    }
