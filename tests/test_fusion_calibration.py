"""Recalibration of the fusion stacker (Platt / isotonic), chosen by cross-validated Brier.

Synthetic data only.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import brier_score_loss
from sklearn.utils.validation import check_is_fitted

import lungrisk.fusion.calibration as calibration
from lungrisk.clinical.model import PlattCalibrated
from lungrisk.fusion.calibration import (
    DEFAULT_METHODS,
    IsotonicCalibrated,
    base_estimator,
    calibrate,
    calibration_method,
    check_methods,
    recalibrate_probabilities,
    select_calibration,
)
from lungrisk.fusion.stacking import build_meta_model

FEATURES = ["prob_a", "prob_b"]


def expit(x):
    return 1 / (1 + np.exp(-x))


def draw(n, rng, *, intercept=0.0, outcome=None):
    """Two stage probabilities (expit of independent scores) and a label.

    By default the label's log-odds are ``intercept + score_a + score_b`` (the logistic
    stacker is the right model); ``outcome`` maps the stacker-like score to P(label=1)
    instead."""
    z = rng.normal(size=(n, 2))
    lin = z[:, 0] + z[:, 1]
    p_true = expit(intercept + lin) if outcome is None else outcome(expit(lin))
    y = (rng.random(n) < p_true).astype(int)
    X = pd.DataFrame(expit(z), columns=FEATURES)
    return X, y


def patient_ids(n, start=0):
    return np.array([f"P{i:05d}" for i in range(start, start + n)])


@pytest.fixture
def fitted():
    """A stacker fitted on one cohort, and a validation cohort with a higher baseline risk
    (the stacker underestimates it there: a shift Platt scaling can correct)."""
    rng = np.random.default_rng(0)
    X_fit, y_fit = draw(400, rng, intercept=-1.0)
    stacker = build_meta_model({"type": "logistic_regression"}, seed=0).fit(X_fit, y_fit)
    X_val, y_val = draw(240, rng, intercept=0.3)
    return stacker, X_val, y_val, patient_ids(len(y_val))


# --- check_methods --------------------------------------------------------------------


def test_check_methods():
    assert check_methods(("platt", "isotonic")) == ["platt", "isotonic"]
    assert check_methods(["none"]) == ["none"]
    assert DEFAULT_METHODS == ("platt", "isotonic")


@pytest.mark.parametrize("methods", [[], ["sigmoid"], ["platt", "platt"], ["Platt"]])
def test_check_methods_rejects(methods):
    with pytest.raises(ValueError, match="distinct values"):
        check_methods(methods)


# --- IsotonicCalibrated / calibrate ----------------------------------------------------


def test_isotonic_wrapper_is_monotone_bounded_and_leaves_the_stacker(fitted):
    stacker, X, y, _ = fitted
    coef = stacker[-1].coef_.copy()
    raw_before = stacker.predict_proba(X)[:, 1]

    pipe = calibrate(stacker, "isotonic", X, y)
    model = pipe[-1]
    assert isinstance(model, IsotonicCalibrated)
    assert model.estimator is stacker[-1]
    check_is_fitted(model)
    assert not IsotonicCalibrated(stacker[-1]).__sklearn_is_fitted__()

    proba = pipe.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert ((proba >= 0) & (proba <= 1)).all()
    raw = stacker.predict_proba(X)[:, 1]
    order = np.argsort(raw, kind="stable")
    assert (np.diff(proba[order, 1]) >= -1e-12).all()  # non-decreasing in the raw score
    np.testing.assert_array_equal(pipe.predict(X), (proba[:, 1] > 0.5).astype(int))
    np.testing.assert_array_equal(model.classes_, [0, 1])

    # Scores outside the fitted range are clipped to the end values.
    extreme = pd.DataFrame({"prob_a": [1e-9, 1 - 1e-9], "prob_b": [1e-9, 1 - 1e-9]})
    ends = model.isotonic_.predict([raw.min(), raw.max()])
    np.testing.assert_allclose(pipe.predict_proba(extreme)[:, 1], ends)

    np.testing.assert_array_equal(stacker[-1].coef_, coef)  # the stacker was not refitted
    np.testing.assert_array_equal(stacker.predict_proba(X)[:, 1], raw_before)


@pytest.mark.parametrize(
    ("method", "wrapper"), [("platt", PlattCalibrated), ("isotonic", IsotonicCalibrated)]
)
def test_calibrate_returns_a_new_pipeline(fitted, method, wrapper):
    stacker, X, y, _ = fitted
    X_before, y_before = X.copy(), y.copy()
    before = stacker.predict_proba(X)[:, 1]

    pipe = calibrate(stacker, method, X, y)
    assert pipe is not stacker
    assert [name for name, _ in pipe.steps] == [name for name, _ in stacker.steps]
    assert isinstance(pipe[-1], wrapper)
    assert pipe[0] is stacker[0]  # the same fitted logit step
    assert not isinstance(stacker[-1], wrapper)  # the original keeps its own final step
    assert calibration_method(pipe) == method
    assert base_estimator(pipe[-1]) is stacker[-1]
    np.testing.assert_array_equal(stacker.predict_proba(X)[:, 1], before)
    pd.testing.assert_frame_equal(X, X_before)
    np.testing.assert_array_equal(y, y_before)


def test_calibrate_none_is_the_stacker_itself(fitted):
    stacker, X, y, _ = fitted
    assert calibrate(stacker, "none", X, y) is stacker
    assert calibration_method(stacker) == "none"
    assert base_estimator(stacker[-1]) is stacker[-1]


def test_calibrate_rejects_unknown_method(fitted):
    stacker, X, y, _ = fitted
    with pytest.raises(ValueError, match="distinct values"):
        calibrate(stacker, "beta", X, y)


@pytest.mark.parametrize("method", ["platt", "isotonic", "none"])
def test_recalibrate_probabilities_matches_the_pipeline(fitted, method):
    stacker, X, y, _ = fitted
    pipe = calibrate(stacker, method, X, y)
    raw = stacker.predict_proba(X)[:, 1]
    np.testing.assert_allclose(
        recalibrate_probabilities(pipe[-1], raw), pipe.predict_proba(X)[:, 1], rtol=1e-7, atol=1e-10
    )


def test_platt_corrects_a_baseline_shift(fitted):
    stacker, X, y, _ = fitted
    raw = stacker.predict_proba(X)[:, 1]
    assert raw.mean() < y.mean()  # underestimates on the validation cohort
    pipe = calibrate(stacker, "platt", X, y)
    assert pipe[-1].intercept_ > 0
    assert pipe.predict_proba(X)[:, 1].mean() == pytest.approx(y.mean(), abs=0.01)


# --- select_calibration --------------------------------------------------------------


def test_choice_is_the_lowest_cross_validated_brier(fitted):
    stacker, X, y, patients = fitted
    choice = select_calibration(stacker, X, y, patients, n_splits=5, seed=3)
    assert set(choice.cv_brier) == {"platt", "isotonic"}
    assert choice.cv_brier[choice.method] == min(choice.cv_brier.values())
    assert choice.n_splits == 5
    assert calibration_method(choice.pipeline) == choice.method
    assert choice.oof.shape == (len(y),) and np.isfinite(choice.oof).all()
    assert brier_score_loss(y, choice.oof) == pytest.approx(choice.cv_brier[choice.method])
    raw = stacker.predict_proba(X)[:, 1]
    assert choice.uncalibrated_brier == pytest.approx(brier_score_loss(y, raw))
    # The winner is refitted on every validation patient.
    refit = calibrate(stacker, choice.method, X, y)
    np.testing.assert_allclose(choice.pipeline.predict_proba(X), refit.predict_proba(X))
    assert choice.to_dict() == {
        "method": choice.method,
        "cv_brier": choice.cv_brier,
        "uncalibrated_brier": choice.uncalibrated_brier,
        "n_splits": 5,
    }
    assert "oof" not in repr(choice)


def test_isotonic_wins_in_sample_but_cross_validation_can_prefer_platt(fitted):
    """Isotonic regression always has the lowest Brier on the points it was fitted on, so
    choosing in-sample would always pick it. With a logistic miscalibration and a few
    hundred patients the cross-validated choice is Platt."""
    stacker, X, y, patients = fitted
    in_sample = {
        m: brier_score_loss(y, calibrate(stacker, m, X, y).predict_proba(X)[:, 1])
        for m in ("platt", "isotonic")
    }
    assert in_sample["isotonic"] <= in_sample["platt"]
    choice = select_calibration(stacker, X, y, patients, n_splits=5, seed=3)
    assert choice.method == "platt"
    assert choice.cv_brier["platt"] < choice.uncalibrated_brier


def test_isotonic_wins_on_a_step_shaped_miscalibration():
    """A staircase outcome a logistic map cannot follow, with enough patients."""
    rng = np.random.default_rng(1)
    X_fit, y_fit = draw(400, rng)
    stacker = build_meta_model({"type": "logistic_regression"}, seed=0).fit(X_fit, y_fit)
    X, y = draw(3000, rng, outcome=lambda p: np.select([p < 0.4, p < 0.6], [0.05, 0.8], 0.85))
    choice = select_calibration(stacker, X, y, patient_ids(len(y)), n_splits=5, seed=0)
    assert choice.method == "isotonic"
    assert choice.cv_brier["isotonic"] < choice.cv_brier["platt"]


def test_none_can_be_selected(fitted):
    stacker, X, y, patients = fitted
    choice = select_calibration(stacker, X, y, patients, methods=["none"], n_splits=3, seed=0)
    assert choice.method == "none"
    assert choice.pipeline is stacker
    np.testing.assert_allclose(choice.oof, stacker.predict_proba(X)[:, 1])
    assert choice.cv_brier["none"] == pytest.approx(choice.uncalibrated_brier)


@pytest.mark.parametrize("methods", [["isotonic", "platt"], ["platt", "isotonic"]])
def test_ties_go_to_the_earlier_method(fitted, monkeypatch, methods):
    stacker, X, y, patients = fitted
    # Every method gives the same probabilities: a tie on every Brier score.
    monkeypatch.setattr(calibration, "calibrate", lambda pipe, method, X, y: pipe)
    choice = select_calibration(stacker, X, y, patients, methods=methods, n_splits=3, seed=0)
    assert len(set(choice.cv_brier.values())) == 1
    assert choice.method == methods[0]


def test_same_seed_same_choice(fitted):
    stacker, X, y, patients = fitted
    a = select_calibration(stacker, X, y, patients, n_splits=5, seed=4)
    b = select_calibration(stacker, X, y, patients, n_splits=5, seed=4)
    assert a.to_dict() == b.to_dict()
    np.testing.assert_array_equal(a.oof, b.oof)


def test_folds_keep_each_patient_together(fitted, monkeypatch):
    """Two rows per patient: no patient is in a fold's fitting and scoring rows."""
    stacker, X, y, _ = fitted
    patients = np.repeat(patient_ids(len(y) // 2), 2)
    y = np.repeat(y[::2], 2)  # one label per patient
    fit_rows = []
    real = calibration.calibrate

    def spy(pipe, method, X_part, y_part):
        fit_rows.append(X_part.index.to_numpy())
        return real(pipe, method, X_part, y_part)

    monkeypatch.setattr(calibration, "calibrate", spy)
    select_calibration(stacker, X, y, patients, n_splits=4, seed=0)
    folds = fit_rows[:-1]  # the last call refits the winner on all rows
    assert len(folds) == 2 * 4 and len(fit_rows[-1]) == len(y)
    for rows in folds:
        scored = np.setdiff1d(np.arange(len(y)), rows)
        assert set(patients[rows]).isdisjoint(patients[scored])


def test_inputs_are_not_modified(fitted):
    stacker, X, y, patients = fitted
    X_before, y_before, p_before = X.copy(), y.copy(), patients.copy()
    coef = stacker[-1].coef_.copy()
    select_calibration(stacker, X, y, patients, n_splits=5, seed=0)
    pd.testing.assert_frame_equal(X, X_before)
    np.testing.assert_array_equal(y, y_before)
    np.testing.assert_array_equal(patients, p_before)
    np.testing.assert_array_equal(stacker[-1].coef_, coef)
    assert not isinstance(stacker[-1], PlattCalibrated | IsotonicCalibrated)


def test_select_calibration_errors(fitted):
    stacker, X, y, patients = fitted
    with pytest.raises(ValueError, match="same length"):
        select_calibration(stacker, X, y[:-1], patients[:-1], seed=0)
    with pytest.raises(ValueError, match="same length"):
        select_calibration(stacker, X, y, patients[:-1], seed=0)
    with pytest.raises(ValueError, match="distinct values"):
        select_calibration(stacker, X, y, patients, methods=["beta"], seed=0)
    with pytest.raises(ValueError, match="n_splits >= 2"):
        select_calibration(stacker, X, y, patients, n_splits=1, seed=0)
    few = y.copy()
    few[np.flatnonzero(few == 1)[3:]] = 0  # three positives left
    with pytest.raises(ValueError, match="3 positive"):
        select_calibration(stacker, X, few, patients, n_splits=5, seed=0)
    with pytest.raises(ValueError, match="0 positive"):
        select_calibration(stacker, X, np.zeros_like(y), patients, n_splits=2, seed=0)
