"""Read per-patient tables (CSV / Parquet) with the patient ID always as text.

Patient IDs are matched across tables (clinical table, CT manifest, split file). Read as
numbers, "0012" would become 12 in one table and stay "0012" in another, and the same
patient would silently fail to match. Tests in ``tests/test_tables.py``.
"""

from __future__ import annotations

from collections.abc import Sequence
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


def schema_summary(
    df: pd.DataFrame, *, max_categories: int = 20, hide_values: Sequence[str] = ()
) -> pd.DataFrame:
    """One row per column: dtype, missing, distinct values, numeric range, categories.

    Category values are listed only for non-float columns with at most
    ``max_categories`` distinct values that repeat (fewer distinct values than filled
    rows), and never for ``hide_values`` columns (pass ID and date columns), so
    per-patient values are not printed; float columns (measurements, coordinates) get
    their min and max instead. ``df`` is not modified.
    """
    rows = []
    for col in df.columns:
        s = df[col]
        n_unique = int(s.nunique(dropna=True))
        numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        show_range = numeric and bool(s.notna().any()) and col not in hide_values
        values = ""
        repeats = n_unique < int(s.notna().sum())
        listable = col not in hide_values and not pd.api.types.is_float_dtype(s)
        if listable and repeats and 0 < n_unique <= max_categories:
            values = ", ".join(sorted(str(v) for v in s.dropna().unique()))
        rows.append(
            {
                "column": col,
                "dtype": str(s.dtype),
                "n_missing": int(s.isna().sum()),
                "pct_missing": round(100 * float(s.isna().mean()), 2) if len(s) else 0.0,
                "n_unique": n_unique,
                "min": s.min() if show_range else None,
                "max": s.max() if show_range else None,
                "values": values,
            }
        )
    return pd.DataFrame(rows)
