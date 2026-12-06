"""Late fusion by stacking: combine each stage's predicted probability per patient.

The meta-model is a logistic regression on ``logit(prob)`` of every input stage, so with
one input and coefficient 1 it would reproduce that input. Its features are the inputs'
out-of-sample predictions (see ``lungrisk.common.predictions``). Tests in
``tests/test_fusion.py``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from lungrisk.common.log import get_logger
from lungrisk.common.predictions import PROB_COL, SPLIT_COL
from lungrisk.common.splits import PatientLeakageError

logger = get_logger(__name__)

# Numerical guard only (not a clinical value): keeps logit(0) and logit(1) finite.
PROB_CLIP = 1e-6
SUPPORTED_META_MODELS = ("logistic_regression",)


def prob_column(stage: str) -> str:
    return f"{PROB_COL}_{stage}"


def logit(prob: ArrayLike) -> np.ndarray:
    """``log(p / (1 - p))`` with ``p`` clipped to ``[PROB_CLIP, 1 - PROB_CLIP]``."""
    p = np.asarray(prob, dtype=float)
    if np.isnan(p).any():
        raise ValueError("Probabilities contain NaN")
    if (p < 0).any() or (p > 1).any():
        raise ValueError("Probabilities must be in [0, 1]")
    p = np.clip(p, PROB_CLIP, 1 - PROB_CLIP)
    return np.log(p) - np.log1p(-p)


def combine_predictions(
    preds: Mapping[str, pd.DataFrame], *, patient_col: str, label_col: str
) -> pd.DataFrame:
    """Join per-stage prediction tables into ``[patient, split, label, prob_<stage>...]``.

    Keeps only patients present in every input (inner join), sorted by patient ID.
    Raises if a patient's label or split differs between inputs. Inputs are not modified.
    """
    if len(preds) < 2:
        raise ValueError(f"Fusion needs at least two inputs, got {list(preds)}")
    wide = None
    for stage, frame in preds.items():
        part = frame[[patient_col, SPLIT_COL, label_col, PROB_COL]].rename(
            columns={
                SPLIT_COL: f"{SPLIT_COL}_{stage}",
                label_col: f"{label_col}_{stage}",
                PROB_COL: prob_column(stage),
            }
        )
        if part[patient_col].duplicated().any():
            raise ValueError(f"{stage} predictions list a patient more than once")
        wide = (
            part
            if wide is None
            else wide.merge(part, on=patient_col, how="inner", validate="one_to_one")
        )
    for stage, frame in preds.items():
        n_dropped = len(frame) - len(wide)
        if n_dropped:
            logger.info("%d %s patient(s) are missing from another input", n_dropped, stage)

    stages = list(preds)
    splits = wide[[f"{SPLIT_COL}_{s}" for s in stages]]
    if (splits.nunique(axis=1) > 1).any():
        raise PatientLeakageError(
            f"{int((splits.nunique(axis=1) > 1).sum())} patient(s) are out-of-fold in one "
            "input and test in another; the inputs used different patient splits"
        )
    labels = wide[[f"{label_col}_{s}" for s in stages]]
    if (labels.nunique(axis=1) > 1).any():
        raise ValueError(
            f"{int((labels.nunique(axis=1) > 1).sum())} patient(s) have different labels "
            "in different inputs; fix the source tables"
        )
    out = pd.DataFrame(
        {
            patient_col: wide[patient_col].to_numpy(),
            SPLIT_COL: splits.iloc[:, 0].to_numpy(),
            label_col: labels.iloc[:, 0].astype(int).to_numpy(),
        }
    )
    for stage in stages:
        out[prob_column(stage)] = wide[prob_column(stage)].astype(float).to_numpy()
    return out.sort_values(patient_col).reset_index(drop=True)


def build_meta_model(model_cfg: dict[str, Any], *, seed: int) -> Pipeline:
    """Unfitted ``Pipeline(logit -> LogisticRegression)``; input: probability columns."""
    model_type = model_cfg.get("type", "logistic_regression")
    params = dict(model_cfg.get("params") or {})
    if "random_state" in params:
        raise ValueError("Do not set random_state in model.params; it comes from 'seed'")
    if model_type not in SUPPORTED_META_MODELS:
        raise ValueError(
            f"Unknown fusion model.type {model_type!r}; expected one of {SUPPORTED_META_MODELS}"
        )
    return Pipeline(
        [
            ("logit", FunctionTransformer(logit, feature_names_out="one-to-one")),
            ("model", LogisticRegression(**{"max_iter": 1000, **params}, random_state=seed)),
        ]
    )
