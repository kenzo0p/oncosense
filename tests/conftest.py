"""Shared fixtures. All data here is synthetic; tests never read data/."""

from __future__ import annotations

import os
import sys

# The test suite is the one place where torch (CT tests) and xgboost (clinical tests) share
# a process. On macOS they load two different OpenMP runtimes, which segfaults unless
# OpenMP is single-threaded. Must run before either library is imported. Project code
# keeps them in separate processes instead (see CLAUDE.md, test_openmp_processes.py).
if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")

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


@pytest.fixture
def clinical_df() -> pd.DataFrame:
    return make_clinical_df()


def make_clinical_df() -> pd.DataFrame:
    """Synthetic one-row-per-patient clinical table for pipeline tests.

    Column names are deliberately generic: the effect sizes are arbitrary and carry no
    medical meaning. ``num_signal`` drives the label; ``num_noise`` does not.
    """
    rng = np.random.default_rng(42)
    n = 300
    signal = rng.normal(size=n)
    logits = 1.5 * signal - 1.0
    df = pd.DataFrame(
        {
            "patient_id": [f"S{i:04d}" for i in range(n)],
            "label": (rng.random(n) < 1 / (1 + np.exp(-logits))).astype(int),
            "num_signal": signal,
            "num_noise": rng.normal(size=n),
            "cat_a": rng.choice(["x", "y", "z"], size=n),
        }
    )
    df.loc[rng.choice(n, 20, replace=False), "num_noise"] = np.nan  # some missingness
    df.loc[rng.choice(n, 10, replace=False), "cat_a"] = np.nan
    return df


def write_split(path, frame: pd.DataFrame, *, test_size: float = 0.25, seed: int = 7):
    """Write a shared patient split for ``frame`` (patient_id / label) to ``path``."""
    from lungrisk.common.cohort_split import assign_split

    table = assign_split(
        frame[["patient_id", "label"]].drop_duplicates(),
        patient_col="patient_id",
        label_col="label",
        test_size=test_size,
        seed=seed,
    )
    table.to_csv(path, index=False)
    return path


@pytest.fixture
def clinical_cfg(tmp_path, clinical_df) -> dict:
    """Minimal Stage 1 config writing runs/models into tmp_path, with a shared split."""
    split_file = write_split(tmp_path / "splits.csv", clinical_df)
    return {
        "seed": 7,
        "run_name": "clinical_test",
        "paths": {
            "reports_dir": str(tmp_path / "reports"),
            "models_dir": str(tmp_path / "models"),
            "predictions_dir": str(tmp_path / "predictions"),
        },
        "data": {"patient_col": "patient_id", "label_col": "label"},
        "split": {"file": str(split_file), "test_size": 0.25, "stratify": True},
        "cv": {"n_splits": 3},
        "evaluation": {"n_bootstrap": 200, "ci_level": 0.95, "calibration_bins": 5},
        "features": {"numeric": ["num_signal", "num_noise"], "categorical": ["cat_a"]},
        "preprocess": {"missing_indicator": True},
        "model": {"type": "logistic_regression", "params": {}},
    }


def train_tabular_stages(root, clinical_df: pd.DataFrame, *, model_type="logistic_regression"):
    """Stage 1 on ``clinical_df``, a synthetic Stage 2 prediction file, then Stage 3.

    Returns ``(explain_cfg, results)`` with every output under ``root``.
    """
    from lungrisk.clinical.train import train_clinical
    from lungrisk.fusion.train import train_fusion

    split_file = write_split(root / "splits.csv", clinical_df)
    paths = {
        "reports_dir": str(root / "reports"),
        "models_dir": str(root / "models"),
        "predictions_dir": str(root / "predictions"),
        "explanations_dir": str(root / "explanations"),
    }
    common = {
        "seed": 7,
        "paths": paths,
        "data": {"patient_col": "patient_id", "label_col": "label"},
        "split": {"file": str(split_file), "test_size": 0.25, "stratify": True},
        "evaluation": {"n_bootstrap": 50, "ci_level": 0.95, "calibration_bins": 5},
        "cv": {"n_splits": 3},
    }
    params = {"n_estimators": 30} if model_type == "xgboost" else {}
    clinical_path = root / "clinical.csv"
    clinical_df.to_csv(clinical_path, index=False)
    clinical = train_clinical(
        {
            **common,
            "run_name": "clinical_test",
            "data": {**common["data"], "clinical_path": str(clinical_path)},
            "features": {"numeric": ["num_signal", "num_noise"], "categorical": ["cat_a"]},
            "preprocess": {"missing_indicator": True},
            "model": {"type": model_type, "params": params},
        }
    )
    # Synthetic Stage 2 output on the same split (a CT model is not needed here).
    split = pd.read_csv(split_file, dtype={"patient_id": str}).set_index("patient_id")
    rng = np.random.default_rng(3)
    y = clinical_df["label"].to_numpy()
    ct_path = root / "predictions" / "20261201-000000_ct_synthetic_ct.csv"
    pd.DataFrame(
        {
            "patient_id": clinical_df["patient_id"],
            "split": np.where(
                split.loc[clinical_df["patient_id"], "split"] == "train", "oof", "test"
            ),
            "label": y,
            "prob": 1 / (1 + np.exp(-(2 * y - 1 + rng.normal(size=len(y))))),
        }
    ).to_csv(ct_path, index=False)
    fusion = train_fusion(
        {
            **common,
            "run_name": "fusion_test",
            "fusion": {
                "strategy": "late",
                "inputs": {"clinical": str(clinical.predictions_path), "ct": str(ct_path)},
            },
            "model": {"type": "logistic_regression", "params": {}},
        }
    )
    explain_cfg = {
        **common,
        "run_name": "explain_test",
        "explain": {
            "clinical_run": "latest",
            "fusion_run": "latest",
            "tabular_models": ["clinical", "fusion"],
            "background_size": 100,
        },
    }
    return explain_cfg, {"clinical": clinical, "fusion": fusion}
