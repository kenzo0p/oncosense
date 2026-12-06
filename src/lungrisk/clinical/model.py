"""Stage 1 model construction: preprocessing + classifier in one sklearn ``Pipeline``.

Supported ``model.type`` values in ``configs/clinical.yaml``:

* ``logistic_regression``: interpretable baseline (sklearn ``LogisticRegression``)
* ``xgboost``: gradient-boosted trees (``xgboost.XGBClassifier``)

Class weighting / resampling is deliberately not applied by default: it distorts
predicted probabilities, and this project reports calibration for every model.
"""

from __future__ import annotations

from typing import Any

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from lungrisk.clinical.features import build_preprocessor

SUPPORTED_MODELS = ("logistic_regression", "xgboost")


def build_estimator(model_cfg: dict[str, Any], *, seed: int) -> Any:
    """Create an unfitted classifier from the ``model`` section of the config."""
    model_type = model_cfg.get("type")
    params = dict(model_cfg.get("params") or {})
    if "random_state" in params:
        raise ValueError("Do not set random_state in model.params; it comes from 'seed'")

    if model_type == "logistic_regression":
        return LogisticRegression(**{"max_iter": 1000, **params}, random_state=seed)
    if model_type == "xgboost":
        from xgboost import XGBClassifier  # optional heavy import

        return XGBClassifier(**{"eval_metric": "logloss", **params}, random_state=seed)
    raise ValueError(f"Unknown model.type {model_type!r}; expected one of {SUPPORTED_MODELS}")


def build_pipeline(cfg: dict[str, Any]) -> Pipeline:
    """Unfitted ``Pipeline(preprocess -> model)`` for the clinical config ``cfg``."""
    features = cfg["features"]
    preprocess = build_preprocessor(
        features.get("numeric") or [],
        features.get("categorical") or [],
        missing_indicator=cfg.get("preprocess", {}).get("missing_indicator", True),
    )
    return Pipeline(
        [("preprocess", preprocess), ("model", build_estimator(cfg["model"], seed=cfg["seed"]))]
    )
