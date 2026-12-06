"""Stage 1 model construction: preprocessing + classifier in one sklearn ``Pipeline``.

Model types (``models:`` in ``configs/clinical.yaml``; an older single ``model: {type,
params}`` section is still read):

* ``logistic_regression``: interpretable baseline (sklearn ``LogisticRegression``)
* ``xgboost``: gradient-boosted trees (``xgboost.XGBClassifier``)
* ``mlp``: small neural network (sklearn ``MLPClassifier``; no torch in tabular code)

Class imbalance: ``class_weight: balanced`` gives each training patient the weight
``n / (2 * n_class)`` (:func:`sample_weights`); nothing is resampled and the validation and
test patients are never touched. Weighting raises the predicted probabilities, so
:func:`recalibrate` fits Platt scaling (logistic recalibration of the model's log-odds) on
the validation patients: Platt JC. Probabilistic outputs for support vector machines and
comparisons to regularized likelihood methods. In: Advances in Large Margin Classifiers.
MIT Press; 1999:61-74.

Tests in ``tests/test_clinical_model.py``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from lungrisk.clinical.features import build_preprocessor

SUPPORTED_MODELS = ("logistic_regression", "xgboost", "mlp")
CLASS_WEIGHTS = (None, "balanced")
RECALIBRATED_SUFFIX = "_recalibrated"


def build_estimator(model_cfg: Mapping[str, Any], *, seed: int) -> Any:
    """Create an unfitted classifier from ``{"type": ..., "params": {...}}``."""
    model_type = model_cfg.get("type")
    params = dict(model_cfg.get("params") or {})
    if "random_state" in params:
        raise ValueError("Do not set random_state in model params; it comes from 'seed'")

    if model_type == "logistic_regression":
        return LogisticRegression(**{"max_iter": 1000, **params}, random_state=seed)
    if model_type == "xgboost":
        from xgboost import XGBClassifier  # optional heavy import

        return XGBClassifier(**{"eval_metric": "logloss", **params}, random_state=seed)
    if model_type == "mlp":
        from sklearn.neural_network import MLPClassifier

        if "hidden_layer_sizes" in params:  # YAML gives a list
            params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
        return MLPClassifier(**params, random_state=seed)
    raise ValueError(f"Unknown model type {model_type!r}; expected one of {SUPPORTED_MODELS}")


def model_specs(cfg: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """``{name: {"type", "params"}}`` from ``models:`` (or a single legacy ``model:``)."""
    if cfg.get("models"):
        specs = {}
        for name, spec in cfg["models"].items():
            spec = spec or {}
            specs[name] = {"type": spec.get("type", name), "params": spec.get("params") or {}}
    elif cfg.get("model"):
        model_type = cfg["model"].get("type")
        specs = {model_type: {"type": model_type, "params": cfg["model"].get("params") or {}}}
    else:
        raise ValueError("Configure the Stage 1 models under `models:`")
    for name, spec in specs.items():
        if spec["type"] not in SUPPORTED_MODELS:
            raise ValueError(f"Model {name!r}: unknown type {spec['type']!r}")
        if name.endswith(RECALIBRATED_SUFFIX):
            raise ValueError(f"Model names must not end with {RECALIBRATED_SUFFIX!r}")
    return specs


def build_pipeline(cfg: Mapping[str, Any], spec: Mapping[str, Any] | None = None) -> Pipeline:
    """Unfitted ``Pipeline(preprocess -> model)``; ``spec`` defaults to the only model."""
    if spec is None:
        specs = model_specs(cfg)
        if len(specs) != 1:
            raise ValueError("Several models configured; pass the spec to build")
        spec = next(iter(specs.values()))
    features = cfg["features"]
    preprocess = build_preprocessor(
        features.get("numeric") or [],
        features.get("categorical") or [],
        missing_indicator=cfg.get("preprocess", {}).get("missing_indicator", True),
    )
    return Pipeline(
        [("preprocess", preprocess), ("model", build_estimator(spec, seed=cfg["seed"]))]
    )


def sample_weights(y: ArrayLike, class_weight: str | None) -> np.ndarray | None:
    """Per-patient training weights: ``balanced`` -> ``n / (n_classes * n_class)``."""
    if class_weight not in CLASS_WEIGHTS:
        raise ValueError(f"class_weight must be one of {CLASS_WEIGHTS}, got {class_weight!r}")
    if class_weight is None:
        return None
    return compute_sample_weight("balanced", np.asarray(y))


def fit_pipeline(pipe: Pipeline, X: Any, y: ArrayLike, weights: ArrayLike | None) -> Pipeline:
    """Fit with optional per-row weights (passed to the classifier only)."""
    if weights is None:
        return pipe.fit(X, y)
    return pipe.fit(X, y, model__sample_weight=np.asarray(weights, dtype=float))


def margin(estimator: Any, X: Any) -> np.ndarray:
    """The classifier's log-odds for class 1."""
    if isinstance(estimator, PlattCalibrated):
        return estimator.decision_function(X)
    if isinstance(estimator, LogisticRegression):
        return np.asarray(estimator.decision_function(X), dtype=float)
    if type(estimator).__name__ == "XGBClassifier":
        return np.asarray(estimator.predict(X, output_margin=True), dtype=float)
    p = np.clip(estimator.predict_proba(X)[:, 1], np.finfo(float).eps, 1 - np.finfo(float).eps)
    return np.log(p / (1 - p))


class PlattCalibrated(ClassifierMixin, BaseEstimator):
    """A fitted binary classifier with recalibrated log-odds:
    ``logit(p) = intercept_ + slope_ * margin(estimator, X)``.

    ``fit`` fits only the two recalibration parameters (the wrapped estimator is used as
    already fitted), on data the estimator was not trained on.
    """

    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator

    def fit(self, X: Any, y: ArrayLike) -> PlattCalibrated:
        lp = margin(self.estimator, X).reshape(-1, 1)
        platt = LogisticRegression(C=np.inf, max_iter=1000).fit(lp, np.asarray(y))
        self.slope_ = float(platt.coef_[0, 0])
        self.intercept_ = float(platt.intercept_[0])
        self.classes_ = np.asarray(self.estimator.classes_)
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self, "slope_")

    def decision_function(self, X: Any) -> np.ndarray:
        return self.intercept_ + self.slope_ * margin(self.estimator, X)

    def predict_proba(self, X: Any) -> np.ndarray:
        p = 1.0 / (1.0 + np.exp(-self.decision_function(X)))
        return np.column_stack([1 - p, p])

    def predict(self, X: Any) -> np.ndarray:
        return self.classes_[(self.decision_function(X) > 0).astype(int)]


def recalibrate(pipe: Pipeline, X_val: Any, y_val: ArrayLike) -> Pipeline:
    """A new pipeline: the same fitted preprocessing and model, Platt-scaled on (X_val,
    y_val). ``pipe`` is not changed."""
    pre, model = pipe.named_steps["preprocess"], pipe.named_steps["model"]
    calibrated = PlattCalibrated(model).fit(pre.transform(X_val), y_val)
    return Pipeline([("preprocess", pre), ("model", calibrated)])
