"""Serving the Stage 1 clinical and Stage 3 fusion runs (synthetic data only)."""

import math

import numpy as np
import pandas as pd
import pytest
from conftest import make_clinical_df, request_features, train_tabular_stages

from lungrisk.clinical.train import train_clinical
from lungrisk.common.predictions import load_predictions
from lungrisk.explain.runs import resolve_stage_run
from lungrisk.serving.tabular import ClinicalModel, FusionModel, load_clinical_model

FEATURES = ["num_signal", "num_noise", "cat_a"]


@pytest.fixture(scope="module", params=["logistic_regression", "xgboost"])
def tabular(request, tmp_path_factory):
    root = tmp_path_factory.mktemp(f"serving_{request.param}")
    df = make_clinical_df()
    cfg, _ = train_tabular_stages(root, df, model_type=request.param)
    runs = {s: resolve_stage_run(cfg, s) for s in ("clinical", "fusion")}
    return cfg, df, runs


def test_clinical_request_path_reproduces_saved_test_predictions(tabular):
    _, df, runs = tabular
    model = load_clinical_model(runs["clinical"], background_size=50, seed=7)
    assert model.verified and model.note is None
    test = runs["clinical"].predictions.query("split == 'test'")
    table = df.set_index("patient_id")
    probs = [
        model.predict(request_features(table.loc[pid], FEATURES), explain=False).probability
        for pid in test["patient_id"]
    ]
    np.testing.assert_allclose(probs, test["prob"], atol=1e-9)


def test_clinical_contributions_add_up_to_the_models_log_odds(tabular):
    _, df, runs = tabular
    model = load_clinical_model(runs["clinical"], background_size=50, seed=7)
    row = request_features(df.iloc[0], FEATURES)
    pred = model.predict(row)
    assert set(pred.contributions) == set(FEATURES)
    logit = math.log(pred.probability / (1 - pred.probability))
    assert pred.base_value + sum(pred.contributions.values()) == pytest.approx(logit, abs=1e-4)


def test_clinical_background_holds_training_patients_only(tabular):
    _, _, runs = tabular
    model = load_clinical_model(runs["clinical"], background_size=50, seed=7)
    preds = runs["clinical"].predictions
    train_ids = set(preds.loc[preds["split"] == "oof", "patient_id"])
    assert len(model.background) == 50
    assert set(model.background.index) <= train_ids
    again = load_clinical_model(runs["clinical"], background_size=50, seed=7)
    assert list(again.background.index) == list(model.background.index)  # seeded


def test_clinical_input_fields_come_from_the_run(tabular):
    _, _, runs = tabular
    model = ClinicalModel(runs["clinical"])
    fields = {f.name: f for f in model.inputs}
    assert list(fields) == FEATURES
    assert fields["num_signal"].kind == "numeric"
    assert fields["cat_a"].categories == ("x", "y", "z")  # "missing" is not offered
    info = model.info()
    assert info["metrics"]["test"]["auc"] > 0.5
    assert {"auc_ci_low", "auc_ci_high", "brier"} <= set(info["metrics"]["test"])


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"num_signal": True}, "finite number"),
        ({"num_signal": "1.0"}, "finite number"),
        ({"num_signal": float("nan")}, "finite number"),
        ({"num_noise": float("inf")}, "finite number"),
        ({"cat_a": 1.5}, "category"),
        ({"cat_a": False}, "category"),
        ({"cat_a": ["x"]}, "category"),
        ({"extra": 1.0}, "Unknown feature"),
    ],
)
def test_clinical_rejects_bad_input(tabular, change, match):
    _, _, runs = tabular
    model = ClinicalModel(runs["clinical"])
    with pytest.raises(ValueError, match=match):
        model.predict({"num_signal": 0.1, "num_noise": 0.2, "cat_a": "x", **change})


def test_clinical_needs_every_field_but_accepts_unknown_values(tabular):
    _, _, runs = tabular
    model = ClinicalModel(runs["clinical"])
    with pytest.raises(ValueError, match="Missing feature"):
        model.predict({"num_signal": 0.1, "cat_a": "x"})
    request = {"num_signal": None, "num_noise": None, "cat_a": None}
    before = dict(request)
    pred = model.predict(request)
    assert 0 < pred.probability < 1 and pred.warnings == []
    assert request == before  # not mutated


def test_clinical_unseen_category_warns(tabular):
    _, _, runs = tabular
    model = ClinicalModel(runs["clinical"])
    pred = model.predict({"num_signal": 0.1, "num_noise": 0.2, "cat_a": "w"})
    assert len(pred.warnings) == 1 and "not seen in training" in pred.warnings[0]


def test_clinical_without_its_table_predicts_unverified_and_unexplained(tabular, tmp_path):
    _, df, runs = tabular
    run = runs["clinical"]
    bare = ClinicalModel(run)  # no table
    assert not bare.verified and bare.background is None
    row = request_features(df.iloc[3], FEATURES)
    full = load_clinical_model(run, background_size=50, seed=7)
    assert bare.predict(row).probability == pytest.approx(full.predict(row).probability)
    assert bare.predict(row).contributions is None
    moved = {**run.config, "data": {**run.config["data"], "clinical_path": str(tmp_path / "x")}}
    from dataclasses import replace

    assert not load_clinical_model(replace(run, config=moved)).verified


def test_clinical_explain_off_still_verifies(tabular):
    _, df, runs = tabular
    model = ClinicalModel(runs["clinical"], table=df, explain=False)
    assert model.verified and model.background is None
    assert model.predict(request_features(df.iloc[0], FEATURES)).contributions is None


def test_clinical_refuses_a_table_that_changed(tabular):
    _, df, runs = tabular
    test_ids = runs["clinical"].predictions.query("split == 'test'")["patient_id"]
    changed = df.copy()
    changed.loc[changed["patient_id"].isin(test_ids), "num_signal"] += 1.0
    with pytest.raises(ValueError, match="does not reproduce"):
        ClinicalModel(runs["clinical"], table=changed)
    relabelled = df.copy()
    relabelled.loc[relabelled["patient_id"] == test_ids.iloc[0], "label"] ^= 1
    with pytest.raises(ValueError, match="Labels"):
        ClinicalModel(runs["clinical"], table=relabelled)


def test_clinical_pack_years_inputs_are_its_source_columns(clinical_cfg, clinical_df, tmp_path):
    rng = np.random.default_rng(0)
    df = clinical_df.assign(
        cigs=rng.integers(0, 40, len(clinical_df)).astype(float),
        years=rng.integers(0, 50, len(clinical_df)).astype(float),
    )
    df.to_csv(tmp_path / "clinical.csv", index=False)
    cfg = {
        **clinical_cfg,
        "data": {**clinical_cfg["data"], "clinical_path": str(tmp_path / "clinical.csv")},
        "features": {
            "numeric": ["num_signal", "pack_years"],
            "categorical": [],
            "pack_years_from": {"cigarettes_per_day": "cigs", "years_smoked": "years"},
        },
    }
    train_clinical(cfg)
    model = load_clinical_model(resolve_stage_run(cfg, "clinical"), background_size=50, seed=7)
    assert [f.name for f in model.inputs] == ["num_signal", "cigs", "years"]
    assert model.info()["derived"] == {"pack_years": ["cigs", "years"]}
    test = model.run.predictions.query("split == 'test'")
    table = df.set_index("patient_id")
    probs = [
        model.predict(request_features(table.loc[p], ["num_signal", "cigs", "years"])).probability
        for p in test["patient_id"]
    ]
    np.testing.assert_allclose(probs, test["prob"], atol=1e-9)
    assert set(model.predict({"num_signal": 0.0, "cigs": 20, "years": 10}).contributions) == {
        "num_signal",
        "pack_years",
    }


# --- fusion --------------------------------------------------------------------------


def fusion_inputs(model: FusionModel) -> pd.DataFrame:
    frames = [
        load_predictions(p, patient_col="patient_id", label_col="label")
        .set_index("patient_id")["prob"]
        .rename(s)
        for s, p in model.input_paths.items()
    ]
    return pd.concat(frames, axis=1, join="inner")


def test_fusion_reproduces_saved_test_predictions(tabular):
    _, _, runs = tabular
    model = FusionModel(runs["fusion"], background_size=50, seed=7)
    assert model.verified
    assert model.input_runs == {
        "clinical": runs["clinical"].name,
        "ct": "20261201-000000_ct_synthetic",
    }
    test = runs["fusion"].predictions.query("split == 'test'")
    inputs = fusion_inputs(model)
    probs = [
        model.predict(inputs.loc[p].to_dict(), explain=False).probability
        for p in test["patient_id"]
    ]
    np.testing.assert_allclose(probs, test["prob"], atol=1e-9)


def test_fusion_contributions_per_stage_add_up(tabular):
    _, _, runs = tabular
    model = FusionModel(runs["fusion"], background_size=50, seed=7)
    train_ids = set(runs["fusion"].predictions.query("split == 'oof'")["patient_id"])
    assert set(model.background.index) <= train_ids
    pred = model.predict({"clinical": 0.2, "ct": 0.9})
    assert set(pred.contributions) == {"clinical", "ct"}
    logit = math.log(pred.probability / (1 - pred.probability))
    assert pred.base_value + sum(pred.contributions.values()) == pytest.approx(logit, abs=1e-6)
    coefs = model.info()["coefficients"]
    assert set(coefs) == {"logit(prob_clinical)", "logit(prob_ct)"}


@pytest.fixture(scope="module", params=["platt", "isotonic"])
def recalibrated(request, tmp_path_factory):
    """A fusion run recalibrated on its validation patients with one method."""
    root = tmp_path_factory.mktemp(f"serving_fusion_{request.param}")
    calibration = {"val_size": 0.5, "methods": [request.param], "cv_folds": 3}
    cfg, _ = train_tabular_stages(root, make_clinical_df(), fusion_calibration=calibration)
    return request.param, resolve_stage_run(cfg, "fusion")


def test_recalibrated_fusion_is_served(recalibrated):
    method, run = recalibrated
    model = FusionModel(run, background_size=50, seed=7)
    assert model.verified and model.calibration == method
    test = run.predictions.query("split == 'test'")
    inputs = fusion_inputs(model)
    probs = [
        model.predict(inputs.loc[p].to_dict(), explain=False).probability
        for p in test["patient_id"]
    ]
    np.testing.assert_allclose(probs, test["prob"], atol=1e-9)

    info = model.info()
    assert info["calibration"] == method and info["horizon_years"] == 1
    assert set(info["coefficients"]) == {"logit(prob_clinical)", "logit(prob_ct)"}
    pred = model.predict({"clinical": 0.2, "ct": 0.9})
    assert 0 <= pred.probability <= 1
    if method == "platt":  # additive in log-odds: explained as before
        assert model.note is None and info["explanations"]
        logit = math.log(pred.probability / (1 - pred.probability))
        total = pred.base_value + sum(pred.contributions.values())
        assert total == pytest.approx(logit, abs=1e-6)
    else:  # a step map: served without SHAP values, and says so
        assert model.background is None and not info["explanations"]
        assert pred.contributions is None and pred.base_value is None
        assert "isotonic" in model.note and info["note"] == model.note


@pytest.mark.parametrize(
    ("probabilities", "match"),
    [
        ({"clinical": 0.2}, "one probability"),
        ({"clinical": 0.2, "ct": 0.3, "other": 0.1}, "one probability"),
        ({"clinical": 1.2, "ct": 0.3}, r"\[0, 1\]"),
        ({"clinical": -0.1, "ct": 0.3}, r"\[0, 1\]"),
        ({"clinical": float("nan"), "ct": 0.3}, r"\[0, 1\]"),
        ({"clinical": True, "ct": 0.3}, r"\[0, 1\]"),
        ({"clinical": "0.2", "ct": 0.3}, r"\[0, 1\]"),
    ],
)
def test_fusion_rejects_bad_input(tabular, probabilities, match):
    _, _, runs = tabular
    model = FusionModel(runs["fusion"], explain=False)
    with pytest.raises(ValueError, match=match):
        model.predict(probabilities)


def test_fusion_accepts_probability_bounds(tabular):
    _, _, runs = tabular
    model = FusionModel(runs["fusion"], explain=False)
    for p in (0, 1):
        assert 0 < model.predict({"clinical": p, "ct": 0.5}).probability < 1  # clipped logit


# --- a Stage 1 run on the schema fields (recalibrated primary model) -------------------


@pytest.fixture(scope="module")
def schema_served(tmp_path_factory):
    from conftest import make_schema_cohort, stage1_cfg

    root = tmp_path_factory.mktemp("serving_schema")
    df = make_schema_cohort()
    df.to_csv(root / "cohort.csv", index=False)
    cfg = stage1_cfg(root, df, models={"logistic_regression": {"params": {}}})
    cfg["data"]["clinical_path"] = str(root / "cohort.csv")
    train_clinical(cfg)
    model = load_clinical_model(resolve_stage_run(cfg, "clinical"), background_size=50, seed=7)
    return df, model


def _schema_request(model, row):
    return request_features(row, [f.name for f in model.inputs])


def test_schema_run_is_served_recalibrated_and_reproduces_its_test_predictions(schema_served):
    df, model = schema_served
    assert model.verified and "Platt-recalibrated" in model.model_type
    assert "pack_years" not in [f.name for f in model.inputs]
    test = model.run.predictions.query("split == 'test'").head(20)
    table = df.set_index("patient_id")
    for pid, prob in zip(test["patient_id"], test["prob"], strict=True):
        pred = model.predict(_schema_request(model, table.loc[pid]))
        assert pred.probability == pytest.approx(prob, abs=1e-9)
        total = pred.base_value + sum(pred.contributions.values())
        assert total == pytest.approx(math.log(prob / (1 - prob)), abs=1e-4)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"bmi": 95.0}, "1 row"),  # outside the run's schema.ranges
        ({"age": 20}, "1 row"),
        ({"sex": "M"}, "sex"),
        ({"copd": 2}, "0 or 1"),
        ({"education": 9}, "levels"),
        ({"smoking_status": "never"}, "1 row"),  # with cigarettes per day > 0
        ({"cigarettes_per_day": -5}, "negative"),
    ],
)
def test_requests_are_checked_against_the_run_schema(schema_served, change, match):
    df, model = schema_served
    request = {**_schema_request(model, df.iloc[0]), **change}
    with pytest.raises(ValueError, match=match):
        model.predict(request)


def test_schema_request_messages_do_not_echo_values(schema_served):
    df, model = schema_served
    with pytest.raises(ValueError) as exc:
        model.predict({**_schema_request(model, df.iloc[0]), "bmi": 93.17})
    assert "93.17" not in str(exc.value)
