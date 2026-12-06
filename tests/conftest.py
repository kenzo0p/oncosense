"""Shared fixtures. All data here is synthetic; tests never read data/."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def cohort() -> pd.DataFrame:
    """200 synthetic patients, 1-3 rows each, patient-level label with ~25% positives."""
    rng = np.random.default_rng(0)
    n_patients = 200
    ids = np.array([f"P{i:04d}" for i in range(n_patients)])
    labels = (rng.random(n_patients) < 0.25).astype(int)
    rows_per_patient = rng.integers(1, 4, size=n_patients)
    df = pd.DataFrame(
        {
            "patient_id": np.repeat(ids, rows_per_patient),
            "label": np.repeat(labels, rows_per_patient),
        }
    )
    df["feature"] = rng.normal(size=len(df)) + df["label"]
    return df


@pytest.fixture
def scores() -> tuple[np.ndarray, np.ndarray]:
    """Labels and moderately informative probabilities (AUC well above 0.5)."""
    rng = np.random.default_rng(1)
    y = (rng.random(400) < 0.3).astype(int)
    logits = 1.5 * y + rng.normal(size=400) - 0.5
    return y, 1 / (1 + np.exp(-logits))
