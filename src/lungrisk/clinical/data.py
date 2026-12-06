"""Load and validate the Stage 1 clinical table.

Expected input: one row per patient, with a patient ID column, a binary label column
(1 = lung cancer, 0 = no lung cancer, as defined by the chosen dataset) and the feature
columns listed in ``configs/clinical.yaml``. Tests in ``tests/test_clinical_data.py``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from lungrisk.clinical.transforms import pack_years

PACK_YEARS_COL = "pack_years"


def load_clinical_table(path: str | Path) -> pd.DataFrame:
    """Read a CSV or Parquet file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Clinical table not found at {path}. Put the dataset under data/raw/ and set "
            "data.clinical_path in configs/clinical.yaml."
        )
    if path.suffix == ".csv":
        return pd.read_csv(path)
    if path.suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file type {path.suffix!r}; use .csv or .parquet")


def _category_string(value: object) -> str:
    # A NaN turns an int-coded column into floats (0 -> 0.0); map whole-number floats
    # back to the int form so 0, 0.0 and "0" are the same category at train and predict.
    if isinstance(value, float | np.floating) and float(value).is_integer():
        return str(int(value))
    return str(value)


def _as_category_strings(s: pd.Series) -> pd.Series:
    """Categories as Python strings (0, 0.0 and "0" agree); missing values stay NaN."""
    return s.map(lambda v: v if pd.isna(v) else _category_string(v)).astype(object)


def prepare_clinical_frame(
    df: pd.DataFrame,
    *,
    patient_col: str,
    label_col: str,
    numeric: Sequence[str],
    categorical: Sequence[str],
    pack_years_from: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Validate the raw table and return ``[patient, label, *numeric, *categorical]``.

    Args:
        df: Raw clinical table, one row per patient.
        patient_col: Patient ID column.
        label_col: Binary outcome column (0/1).
        numeric: Numeric feature columns.
        categorical: Categorical feature columns.
        pack_years_from: Optional ``{"cigarettes_per_day": col, "years_smoked": col}``;
            adds a derived ``pack_years`` column (list it in ``numeric`` to use it).

    The input frame is never modified.
    """
    numeric, categorical = list(numeric), list(categorical)
    features = numeric + categorical
    if not features:
        raise ValueError(
            "No features configured: set features.numeric / features.categorical "
            "in configs/clinical.yaml"
        )
    both = sorted(set(numeric) & set(categorical))
    if both:
        raise ValueError(f"Columns listed as both numeric and categorical: {both}")
    if len(set(features)) != len(features):
        raise ValueError("Duplicate feature names in config")
    if {patient_col, label_col} & set(features):
        raise ValueError("patient/label columns must not be used as features (leakage)")

    out = df.copy()
    if pack_years_from is not None:
        if PACK_YEARS_COL in out.columns:
            raise ValueError(f"'{PACK_YEARS_COL}' already exists; cannot also derive it")
        cpd_col = pack_years_from["cigarettes_per_day"]
        years_col = pack_years_from["years_smoked"]
        for col in (cpd_col, years_col):
            if col not in out.columns:
                raise KeyError(f"pack_years_from column '{col}' not in table")
        out[PACK_YEARS_COL] = pack_years(
            pd.to_numeric(out[cpd_col], errors="raise"),
            pd.to_numeric(out[years_col], errors="raise"),
        )

    missing = [c for c in [patient_col, label_col, *features] if c not in out.columns]
    if missing:
        raise KeyError(f"Columns missing from clinical table: {missing}")

    if out[patient_col].isna().any():
        raise ValueError(f"'{patient_col}' has missing patient IDs")
    dupes = out[patient_col][out[patient_col].duplicated()].unique()
    if len(dupes):
        raise ValueError(
            f"Clinical table must have one row per patient; duplicates e.g. {list(dupes[:5])}"
        )

    labels = out[label_col]
    if labels.isna().any():
        raise ValueError(f"'{label_col}' has missing values; drop or resolve them first")
    if not labels.isin([0, 1]).all():
        raise ValueError(f"'{label_col}' must be binary 0/1, got {sorted(labels.unique())[:5]}")

    for col in numeric:
        try:
            out[col] = pd.to_numeric(out[col], errors="raise").astype(float)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Numeric feature '{col}' has non-numeric values") from exc
        if np.isinf(out[col]).any():
            raise ValueError(f"Numeric feature '{col}' has infinite values")
    for col in categorical:
        out[col] = _as_category_strings(out[col])

    out[label_col] = labels.astype(int)
    return out[[patient_col, label_col, *features]].reset_index(drop=True)
