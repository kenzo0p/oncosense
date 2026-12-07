"""Recalibration of the fusion model on held-out validation patients.

The stacker is fitted on one set of patients; its probabilities are then recalibrated on
other patients (the held-out validation split) with

* ``platt``: Platt scaling, ``logit(p) = a + b * log-odds`` (Platt JC. Probabilistic
  outputs for support vector machines and comparisons to regularized likelihood methods.
  In: Advances in Large Margin Classifiers. MIT Press; 1999:61-74), the same
  ``PlattCalibrated`` as Stage 1, so SHAP and the API handle it;
* ``isotonic``: isotonic regression of the outcome on the stacker's probability, a
  monotone step function (Zadrozny B, Elkan C. Transforming classifier scores into
  accurate multiclass probability estimates. KDD 2002:694-699. doi:10.1145/775047.775151);
* ``none``: the stacker's own probabilities (a baseline; not in the default list).

Choosing by the Brier score of the calibrators on the patients they were fitted on would
always favour isotonic regression (it minimises the squared error over monotone maps on
those very points). So each method is scored by K-fold cross-validation over the
validation patients (out-of-fold Brier), the lowest wins (ties: the earlier method in the
list), and the winner is refitted on all validation patients. Tests in
``tests/test_fusion_calibration.py``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import Pipeline

from lungrisk.clinical.model import PlattCalibrated
from lungrisk.common.splits import patient_kfold

METHODS = ("platt", "isotonic", "none")
DEFAULT_METHODS = ("platt", "isotonic")


class IsotonicCalibrated(ClassifierMixin, BaseEstimator):
    """A fitted binary classifier whose probability is mapped through an isotonic
    regression fitted on data the classifier was not trained on. ``fit`` fits only the
    isotonic map (the wrapped estimator is used as already fitted)."""

    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator

    def fit(self, X: Any, y: ArrayLike) -> IsotonicCalibrated:
        score = self.estimator.predict_proba(X)[:, 1]
        self.isotonic_ = IsotonicRegression(
            y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip"
        ).fit(score, np.asarray(y, dtype=float))
        self.classes_ = np.asarray(self.estimator.classes_)
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self, "isotonic_")

    def predict_proba(self, X: Any) -> np.ndarray:
        p = np.clip(self.isotonic_.predict(self.estimator.predict_proba(X)[:, 1]), 0.0, 1.0)
        return np.column_stack([1 - p, p])

    def predict(self, X: Any) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] > 0.5).astype(int)]


def check_methods(methods: Sequence[str]) -> list[str]:
    methods = list(methods)
    if not methods or any(m not in METHODS for m in methods) or len(set(methods)) < len(methods):
        raise ValueError(f"fusion.calibration.methods must be distinct values of {METHODS}")
    return methods


def calibrate(pipe: Pipeline, method: str, X: pd.DataFrame, y: ArrayLike) -> Pipeline:
    """A new pipeline: the same fitted steps, its final estimator recalibrated on (X, y)
    with ``method``. ``pipe`` is not changed."""
    check_methods([method])
    if method == "none":
        return pipe
    pre, model = pipe[:-1], pipe[-1]
    wrapper = PlattCalibrated if method == "platt" else IsotonicCalibrated
    calibrated = wrapper(model).fit(pre.transform(X), np.asarray(y))
    return Pipeline([*pre.steps, (pipe.steps[-1][0], calibrated)])


def calibration_method(pipe: Pipeline) -> str:
    """``platt``, ``isotonic`` or ``none`` for a (possibly) recalibrated pipeline."""
    model = pipe[-1]
    if isinstance(model, PlattCalibrated):
        return "platt"
    if isinstance(model, IsotonicCalibrated):
        return "isotonic"
    return "none"


def base_estimator(model: Any) -> Any:
    """The estimator inside a recalibration wrapper (or ``model`` itself)."""
    return model.estimator if isinstance(model, PlattCalibrated | IsotonicCalibrated) else model


@dataclass
class CalibrationChoice:
    method: str  # the winner
    cv_brier: dict[str, float]  # out-of-fold Brier per method on the validation patients
    uncalibrated_brier: float  # Brier of the stacker's own probabilities, same patients
    pipeline: Pipeline  # the stacker with the winner refitted on all validation patients
    n_splits: int
    # Out-of-fold calibrated probabilities of the winner (honest validation predictions).
    oof: np.ndarray = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "cv_brier": self.cv_brier,
            "uncalibrated_brier": self.uncalibrated_brier,
            "n_splits": self.n_splits,
        }


def select_calibration(
    pipe: Pipeline,
    X: pd.DataFrame,
    y: ArrayLike,
    patients: ArrayLike,
    *,
    methods: Sequence[str] = DEFAULT_METHODS,
    n_splits: int = 5,
    seed: int,
) -> CalibrationChoice:
    """Score each recalibration of the fitted ``pipe`` by patient-grouped, stratified
    K-fold CV over the validation patients (``X``, ``y``); keep the lowest out-of-fold
    Brier and refit it on all of them. Inputs are not modified."""
    methods = check_methods(methods)
    y = np.asarray(y).astype(int)
    patients = np.asarray(patients)
    if len(y) != len(X) or len(patients) != len(y):
        raise ValueError("X, y and patients must have the same length")
    counts = np.bincount(y, minlength=2)
    if n_splits < 2 or counts.min() < n_splits:
        raise ValueError(
            f"Recalibration CV needs n_splits >= 2 and at least n_splits validation patients "
            f"of each class; got n_splits={n_splits}, {counts[0]} negative and {counts[1]} "
            "positive. Lower fusion.calibration.cv_folds or raise fusion.calibration.val_size"
        )
    frame = pd.DataFrame({"patient": patients, "label": y})
    folds = list(
        patient_kfold(frame, patient_col="patient", n_splits=n_splits, seed=seed, label_col="label")
    )
    oof: dict[str, np.ndarray] = {}
    for method in methods:
        pred = np.full(len(y), np.nan)
        for tr, va in folds:
            if len(np.unique(y[tr])) < 2:
                raise ValueError("A recalibration fold has one class only; lower cv_folds")
            fitted = calibrate(pipe, method, X.iloc[tr], y[tr])
            pred[va] = fitted.predict_proba(X.iloc[va])[:, 1]
        oof[method] = pred
    cv_brier = {m: float(brier_score_loss(y, p)) for m, p in oof.items()}
    best = min(methods, key=lambda m: (cv_brier[m], methods.index(m)))
    return CalibrationChoice(
        method=best,
        cv_brier=cv_brier,
        uncalibrated_brier=float(brier_score_loss(y, pipe.predict_proba(X)[:, 1])),
        pipeline=calibrate(pipe, best, X, y),
        n_splits=n_splits,
        oof=oof[best],
    )


def recalibrate_probabilities(model: Any, prob: ArrayLike) -> np.ndarray:
    """Apply the recalibration of ``model`` (the final step of a recalibrated pipeline) to
    probabilities of the same kind of logistic stacker, e.g. its cross-validation fold
    models' out-of-fold predictions. Platt: ``sigmoid(a + b * logit(p))`` (the log-odds of
    a logistic regression is ``logit(p)``); isotonic: its step map; otherwise unchanged."""
    p = np.asarray(prob, dtype=float)
    if isinstance(model, PlattCalibrated):
        eps = np.finfo(float).eps
        q = np.clip(p, eps, 1 - eps)
        return 1.0 / (1.0 + np.exp(-(model.intercept_ + model.slope_ * np.log(q / (1 - q)))))
    if isinstance(model, IsotonicCalibrated):
        return np.clip(model.isotonic_.predict(p), 0.0, 1.0)
    return p
