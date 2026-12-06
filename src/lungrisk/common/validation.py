"""Checks shared by every per-patient table (clinical table, CT manifest, ...)."""

from __future__ import annotations

import pandas as pd


def check_patient_table(
    df: pd.DataFrame, *, patient_col: str, label_col: str, table: str = "table"
) -> None:
    """Raise unless ``df`` has one row per patient and a complete binary 0/1 label.

    Columns must already exist. ``table`` names the table in error messages.
    """
    missing = [c for c in (patient_col, label_col) if c not in df.columns]
    if missing:
        raise KeyError(f"Columns missing from {table}: {missing}")
    if df[patient_col].isna().any():
        raise ValueError(f"'{patient_col}' has missing patient IDs in {table}")
    dupes = df[patient_col][df[patient_col].duplicated()].unique()
    if len(dupes):
        raise ValueError(
            f"{table} must have one row per patient; duplicates e.g. {list(dupes[:5])}"
        )
    labels = df[label_col]
    if labels.isna().any():
        raise ValueError(f"'{label_col}' has missing values in {table}; resolve them first")
    if not labels.isin([0, 1]).all():
        raise ValueError(f"'{label_col}' must be binary 0/1, got {sorted(labels.unique())[:5]}")
