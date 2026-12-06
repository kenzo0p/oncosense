"""Read per-patient tables (CSV / Parquet) with the patient ID always as text.

Patient IDs are matched across tables (clinical table, CT manifest, split file). Read as
numbers, "0012" would become 12 in one table and stay "0012" in another, and the same
patient would silently fail to match. Tests in ``tests/test_tables.py``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def read_table(path: str | Path, *, patient_col: str | None = None) -> pd.DataFrame:
    """Read a ``.csv`` or ``.parquet`` file; ``patient_col`` (if given) is returned as str."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix == ".csv":
        dtype = {patient_col: str} if patient_col else None
        df = pd.read_csv(path, dtype=dtype)
    elif path.suffix in {".parquet", ".pq"}:
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file type {path.suffix!r}; use .csv or .parquet")
    if patient_col and patient_col in df.columns:
        df[patient_col] = patient_ids_as_text(df[patient_col])
    return df


def patient_ids_as_text(ids: pd.Series) -> pd.Series:
    """IDs as Python str; missing stays missing (so validation can still catch it)."""
    return ids.map(lambda v: v if pd.isna(v) else str(v)).astype(object)
