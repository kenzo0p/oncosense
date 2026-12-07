"""The fusion risk model by horizon: ``{years: probability}`` (synthetic data only)."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from lungrisk.fusion.calibration import calibrate
from lungrisk.fusion.horizons import PLANNED_HORIZONS, FusionRiskModel, check_horizon
from lungrisk.fusion.stacking import build_meta_model

STAGES = ["clinical", "ct"]
FEATURES = ["prob_clinical", "prob_ct"]


def fit_pipeline(seed, *, shift=0.0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(300, 2))
    y = (rng.random(300) < 1 / (1 + np.exp(-(shift + z.sum(axis=1))))).astype(int)
    X = pd.DataFrame(1 / (1 + np.exp(-z)), columns=FEATURES)
    return build_meta_model({"type": "logistic_regression"}, seed=0).fit(X, y), X, y


@pytest.fixture
def pipelines():
    """Two horizons: a longer one with more events (a higher baseline risk)."""
    return {1: fit_pipeline(0, shift=-2.0)[0], 6: fit_pipeline(1, shift=0.0)[0]}


def test_planned_horizons():
    assert PLANNED_HORIZONS == (1, 3, 6)


@pytest.mark.parametrize(("value", "expected"), [(1, 1), (3, 3), (6.0, 6), (np.int64(2), 2)])
def test_check_horizon(value, expected):
    out = check_horizon(value)
    assert out == expected and type(out) is int


def test_check_horizon_unset_names_the_setting():
    with pytest.raises(ValueError, match=r"fusion\.horizon_years") as err:
        check_horizon(None)
    assert "no documented window" in str(err.value)


@pytest.mark.parametrize(
    "value", [True, False, np.True_, "1", 1.5, float("nan"), float("inf"), [1]]
)
def test_check_horizon_rejects_non_whole_numbers(value):
    with pytest.raises(ValueError, match="whole number"):
        check_horizon(value)


@pytest.mark.parametrize("value", [0, -1, -6.0])
def test_check_horizon_rejects_less_than_a_year(value):
    with pytest.raises(ValueError, match=">= 1"):
        check_horizon(value)


def test_predict_proba_one_array_per_horizon(pipelines):
    model = FusionRiskModel(pipelines={6: pipelines[6], 1: pipelines[1]}, stages=STAGES)
    assert model.horizons == [1, 6]
    assert model.features == FEATURES
    _, X, _ = fit_pipeline(5)
    X = X.assign(extra=1.0)[["extra", "prob_ct", "prob_clinical"]]  # order and extras ignored
    before = X.copy()
    out = model.predict_proba(X)
    assert list(out) == [1, 6]
    for h, pipe in pipelines.items():
        np.testing.assert_allclose(out[h], pipe.predict_proba(X[FEATURES])[:, 1])
    assert (out[6] > out[1]).mean() > 0.9  # the 6-year model has the higher baseline
    pd.testing.assert_frame_equal(X, before)


def test_predict_one(pipelines):
    model = FusionRiskModel(pipelines=pipelines, stages=STAGES)
    probabilities = {"ct": 0.7, "clinical": 0.2}
    out = model.predict_one(probabilities)
    assert list(out) == [1, 6] and all(type(v) is float for v in out.values())
    X = pd.DataFrame([{"prob_clinical": 0.2, "prob_ct": 0.7}])
    for h, pipe in pipelines.items():
        assert out[h] == pytest.approx(pipe.predict_proba(X)[0, 1])
    assert probabilities == {"ct": 0.7, "clinical": 0.2}


def test_one_horizon_for_now(pipelines):
    model = FusionRiskModel(pipelines={1: pipelines[1]}, stages=STAGES)
    assert list(model.predict_one({"clinical": 0.1, "ct": 0.4})) == [1]


def test_a_recalibrated_pipeline_is_used_as_it_is(pipelines):
    _, X, y = fit_pipeline(2, shift=1.0)
    cal = calibrate(pipelines[1], "isotonic", X, y)
    model = FusionRiskModel(pipelines={3: cal}, stages=STAGES)
    np.testing.assert_allclose(model.predict_proba(X)[3], cal.predict_proba(X)[:, 1])


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"pipelines": {}, "stages": STAGES}, ValueError, "at least one horizon"),
        ({"stages": ["clinical"]}, ValueError, "two input stages"),
        ({"horizons": {0: None}}, ValueError, ">= 1"),
        ({"horizons": {"3": None}}, ValueError, "whole number"),
        ({"horizons": {None: None}}, ValueError, "horizon_years"),
    ],
)
def test_invalid_models(pipelines, kwargs, error, match):
    args = {"pipelines": pipelines, "stages": STAGES, **kwargs}
    if "horizons" in args:
        args["pipelines"] = {h: pipelines[1] for h in args.pop("horizons")}
    with pytest.raises(error, match=match):
        FusionRiskModel(**args)


def test_prediction_errors(pipelines):
    model = FusionRiskModel(pipelines=pipelines, stages=STAGES)
    with pytest.raises(KeyError, match="prob_ct"):
        model.predict_proba(pd.DataFrame({"prob_clinical": [0.2]}))
    for bad in ({"clinical": 0.2}, {"clinical": 0.2, "ct": 0.3, "other": 0.1}):
        with pytest.raises(ValueError, match="one probability for each"):
            model.predict_one(bad)


def test_load_from_a_run_folder(tmp_path, pipelines):
    paths = {}
    for h, pipe in pipelines.items():
        paths[str(h)] = str(tmp_path / f"fusion_{h}y.joblib")
        joblib.dump(pipe, paths[str(h)])
    inputs = {"clinical": "a_clinical.csv", "ct": "b_ct.csv"}
    (tmp_path / "artifacts.json").write_text(json.dumps({"horizons": paths, "inputs": inputs}))
    model = FusionRiskModel.load(tmp_path)
    assert model.horizons == [1, 6] and model.stages == STAGES
    probabilities = {"clinical": 0.3, "ct": 0.6}
    expected = FusionRiskModel(pipelines=pipelines, stages=STAGES).predict_one(probabilities)
    assert model.predict_one(probabilities) == pytest.approx(expected)


def test_load_refuses_a_run_without_horizons(tmp_path):
    (tmp_path / "artifacts.json").write_text(json.dumps({"inputs": {"clinical": "", "ct": ""}}))
    with pytest.raises(ValueError, match="without horizons"):
        FusionRiskModel.load(tmp_path)
