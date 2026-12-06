"""Patient-level data splits.

Project rule (CLAUDE.md): a patient never appears in both train and test. Every split
helper here splits *patient IDs*, then selects rows, and verifies there is no overlap
before returning. Never use a row-level ``train_test_split`` / ``KFold`` on patient data.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split


class PatientLeakageError(ValueError):
    """Raised when the same patient appears in more than one split."""


def assert_no_patient_overlap(*frames: pd.DataFrame, patient_col: str) -> None:
    """Raise :class:`PatientLeakageError` if any two frames share a patient ID."""
    id_sets = [set(frame[patient_col].unique()) for frame in frames]
    for i in range(len(id_sets)):
        for j in range(i + 1, len(id_sets)):
            shared = id_sets[i] & id_sets[j]
            if shared:
                examples = sorted(map(str, shared))[:5]
                raise PatientLeakageError(
                    f"{len(shared)} patient(s) appear in both split {i} and split {j}, "
                    f"e.g. {examples}"
                )


def patient_labels(df: pd.DataFrame, *, patient_col: str, label_col: str) -> pd.Series:
    """Return one label per patient, indexed by patient ID.

    Raises ``ValueError`` if a patient has more than one distinct label. Aggregate
    row-level labels to the patient level first (e.g. ``groupby(...).max()``).
    """
    n_labels = df.groupby(patient_col)[label_col].nunique(dropna=False)
    inconsistent = n_labels[n_labels > 1]
    if not inconsistent.empty:
        raise ValueError(
            f"{len(inconsistent)} patient(s) have more than one '{label_col}' value, "
            f"e.g. {inconsistent.index[:5].tolist()}; aggregate labels per patient first"
        )
    return df.groupby(patient_col)[label_col].first().sort_index()


def _check_patient_col(df: pd.DataFrame, patient_col: str) -> None:
    if patient_col not in df.columns:
        raise KeyError(f"patient column '{patient_col}' not in DataFrame")
    if df[patient_col].isna().any():
        raise ValueError(f"patient column '{patient_col}' contains missing IDs")


def patient_train_test_split(
    df: pd.DataFrame,
    *,
    patient_col: str,
    test_size: float,
    seed: int,
    label_col: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ``df`` into train/test so that each patient's rows land in exactly one side.

    Args:
        df: Data with one or more rows per patient.
        patient_col: Column holding the patient ID.
        test_size: Fraction of *patients* (not rows) assigned to test.
        seed: Random seed (required).
        label_col: If given, stratify on the patient-level label.
    """
    _check_patient_col(df, patient_col)
    if label_col is not None:
        labels = patient_labels(df, patient_col=patient_col, label_col=label_col)
        patients, stratify = labels.index.to_numpy(), labels.to_numpy()
    else:
        patients, stratify = np.sort(df[patient_col].unique()), None

    train_ids, test_ids = train_test_split(
        patients, test_size=test_size, random_state=seed, stratify=stratify
    )
    train = df[df[patient_col].isin(train_ids)]
    test = df[df[patient_col].isin(test_ids)]
    assert_no_patient_overlap(train, test, patient_col=patient_col)
    return train, test


def patient_kfold(
    df: pd.DataFrame,
    *,
    patient_col: str,
    n_splits: int,
    seed: int,
    label_col: str | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield ``(train_idx, val_idx)`` positional indices for patient-grouped K-fold CV.

    With ``label_col`` the folds are stratified on the label (``StratifiedGroupKFold``).
    """
    _check_patient_col(df, patient_col)
    groups = df[patient_col].to_numpy()

    if label_col is not None:
        patient_labels(df, patient_col=patient_col, label_col=label_col)  # consistency check
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds = splitter.split(df, df[label_col].to_numpy(), groups=groups)
    else:
        patients = np.sort(df[patient_col].unique())
        if n_splits < 2 or n_splits > len(patients):
            raise ValueError(f"n_splits must be in [2, n_patients={len(patients)}]")
        shuffled = np.random.default_rng(seed).permutation(patients)
        folds = (
            (np.flatnonzero(~np.isin(groups, chunk)), np.flatnonzero(np.isin(groups, chunk)))
            for chunk in np.array_split(shuffled, n_splits)
        )

    for train_idx, val_idx in folds:
        assert_no_patient_overlap(df.iloc[train_idx], df.iloc[val_idx], patient_col=patient_col)
        yield train_idx, val_idx
