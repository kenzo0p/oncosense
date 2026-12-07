"""Stage 4 SHAP run on real Stage 1 / Stage 3 runs trained on synthetic data."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from conftest import make_clinical_df, train_tabular_stages

from lungrisk.common.config import ConfigError
from lungrisk.explain.runs import resolve_stage_run
from lungrisk.explain.tabular import explain_clinical, explain_fusion, explain_tabular, main
from lungrisk.fusion.stacking import logit

pytest.importorskip("shap")


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    df = make_clinical_df()
    cfg, results = train_tabular_stages(tmp_path_factory.mktemp("explain"), df)
    return cfg, results, df


@pytest.fixture(scope="module")
def explained(trained):
    cfg, _, _ = trained
    return explain_tabular(cfg)  # reads the table from the Stage 1 run's config


def explain_runs(cfg):
    root = Path(cfg["paths"]["reports_dir"]) / "runs"
    return sorted(p.name for p in root.iterdir() if p.name.endswith("_tabular"))


def test_reports_hold_aggregate_importance_and_figures(trained, explained):
    _, results, _ = trained
    summary = json.loads((explained.run_dir / "importance.json").read_text())
    assert set(summary) == {"clinical", "fusion"}
    clinical = summary["clinical"]
    assert clinical["explained_run"] == results["clinical"].run_dir.name
    assert clinical["output"] == "log-odds"
    assert clinical["n_explained_patients"] == len(results["clinical"].test_patients)
    assert clinical["n_background_patients"] == 100
    assert set(clinical["mean_abs_shap"]) == {"num_signal", "num_noise", "cat_a"}
    assert next(iter(explained.importance["clinical"].index)) == "num_signal"
    assert set(summary["fusion"]["mean_abs_shap"]) == {"clinical", "ct"}
    for model in ("clinical", "fusion"):
        assert (explained.run_dir / "figures" / f"importance_{model}.png").exists()
    assert (explained.run_dir / "config.yaml").exists()


def test_per_patient_values_add_up_to_each_prediction(trained, explained):
    cfg, results, _ = trained
    for model, n_features in (("clinical", 3), ("fusion", 2)):
        path = explained.shap_paths[model]
        assert str(path).startswith(cfg["paths"]["explanations_dir"])
        table = pd.read_csv(path, dtype={"patient_id": str})
        assert set(table["patient_id"]) == results[model].test_patients
        shap_cols = [c for c in table.columns if c.startswith("shap_")]
        assert len(shap_cols) == n_features
        total = table["base_value"] + table[shap_cols].sum(axis=1)
        np.testing.assert_allclose(total, logit(table["prob"]), atol=1e-4)
        assert (path.parent / f"{model}_shap_summary.png").exists()

    saved = pd.read_csv(results["clinical"].predictions_path, dtype={"patient_id": str})
    saved = saved[saved.split == "test"].set_index("patient_id")["prob"]
    table = pd.read_csv(explained.shap_paths["clinical"], dtype={"patient_id": str})
    np.testing.assert_allclose(table.set_index("patient_id")["prob"], saved.loc[table.patient_id])


@pytest.mark.parametrize(
    ("model", "explain"), [("clinical", explain_clinical), ("fusion", explain_fusion)]
)
def test_reference_is_training_patients_and_explained_are_test_patients(trained, model, explain):
    cfg, results, _ = trained
    exp = explain(cfg, resolve_stage_run(cfg, model))
    assert exp.background_patients <= results[model].train_patients
    assert len(exp.background_patients) == 100
    assert set(exp.shap.values.index) == results[model].test_patients


def test_no_patient_ids_in_reports(explained):
    text = "".join(p.read_text() for p in explained.run_dir.glob("*.json"))
    text += (explained.run_dir / "run.log").read_text()
    assert "S0" not in text


def test_same_seed_same_explanations(trained, explained):
    cfg, _, df = trained
    again = explain_tabular(cfg, clinical_df=df)  # same table passed in directly
    for model in ("clinical", "fusion"):
        pd.testing.assert_series_equal(again.importance[model], explained.importance[model])


def test_xgboost_clinical_model(tmp_path, clinical_df):
    pytest.importorskip("xgboost")
    cfg, _ = train_tabular_stages(tmp_path, clinical_df, model_type="xgboost")
    cfg = {**cfg, "explain": {**cfg["explain"], "tabular_models": ["clinical"]}}
    result = explain_tabular(cfg)
    summary = json.loads((result.run_dir / "importance.json").read_text())
    assert set(summary) == {"clinical"}
    assert summary["clinical"]["method"] == "TreeSHAP (shap.TreeExplainer, interventional)"
    assert summary["clinical"]["model_name"] == "xgboost"
    table = pd.read_csv(result.shap_paths["clinical"])
    shap_cols = [c for c in table.columns if c.startswith("shap_")]
    total = table["base_value"] + table[shap_cols].sum(axis=1)
    np.testing.assert_allclose(total, logit(table["prob"]), atol=1e-4)


def test_changed_clinical_table_is_refused_before_a_run_starts(trained):
    cfg, _, df = trained
    before = explain_runs(cfg)
    changed = df.assign(num_signal=df["num_signal"] + 1.0)
    with pytest.raises(ValueError, match="does not reproduce"):
        explain_tabular(cfg, clinical_df=changed)
    with pytest.raises(ValueError, match="not in the table"):
        explain_tabular(cfg, clinical_df=df.iloc[10:])
    assert explain_runs(cfg) == before


@pytest.mark.parametrize(
    ("change", "error", "match"),
    [
        ({"tabular_models": ["ct"]}, ValueError, "tabular_models"),
        ({"tabular_models": ["clinical", "clinical"]}, ValueError, "tabular_models"),
        ({"background_size": 0}, ValueError, "background_size"),
        ({"clinical_run": "20200101-000000_nope"}, FileNotFoundError, "not found"),
    ],
)
def test_config_errors(trained, change, error, match):
    cfg, _, df = trained
    before = explain_runs(cfg)
    bad = {**cfg, "explain": {**cfg["explain"], **change}}
    with pytest.raises(error, match=match):
        explain_tabular(bad, clinical_df=df)
    assert explain_runs(cfg) == before
    with pytest.raises(ConfigError, match="explanations_dir"):
        explain_tabular({**cfg, "paths": {**cfg["paths"], "explanations_dir": None}}, df)


def test_cli(trained, tmp_path, capsys):
    cfg, _, _ = trained
    path = tmp_path / "explain.yaml"
    path.write_text(yaml.safe_dump(cfg))
    main(["--config", str(path)])
    out = capsys.readouterr().out
    assert "num_signal" in out and "mean |SHAP|" in out and "not for clinical use" in out


@pytest.mark.parametrize("model_type", ["logistic_regression", "xgboost"])
def test_recalibrated_model_values_add_up_to_its_log_odds(model_type):
    """A Platt-recalibrated Stage 1 model is explained on its recalibrated log-odds."""
    from lungrisk.clinical.model import build_pipeline, recalibrate
    from lungrisk.explain.tabular import explain_pipeline

    if model_type == "xgboost":
        pytest.importorskip("xgboost")
    df = make_clinical_df()
    cols = ["num_signal", "num_noise", "cat_a"]
    params = {"n_estimators": 20} if model_type == "xgboost" else {}
    cfg = {
        "seed": 0,
        "features": {"numeric": cols[:2], "categorical": cols[2:]},
        "model": {"type": model_type, "params": params},
    }
    fit, val, test = df.iloc[:150], df.iloc[150:250], df.iloc[250:]
    base = build_pipeline(cfg).fit(fit[cols], fit["label"])
    pipe = recalibrate(base, val[cols], val["label"])
    assert pipe.named_steps["model"].slope_ != pytest.approx(1.0)  # a real transform

    shap_values = explain_pipeline(pipe, fit[cols], test[cols])
    p = pipe.predict_proba(test[cols])[:, 1]
    np.testing.assert_allclose(shap_values.margin, logit(p), rtol=1e-5, atol=1e-5)
    total = shap_values.base_value + shap_values.values.sum(axis=1)
    np.testing.assert_allclose(total, logit(p), rtol=1e-4, atol=1e-4)
    # the recalibration rescales every SHAP value of the wrapped model by its slope
    plain = explain_pipeline(base, fit[cols], test[cols])
    slope = pipe.named_steps["model"].slope_
    np.testing.assert_allclose(shap_values.values, slope * plain.values, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_recalibrated_fusion_values_add_up(tmp_path, method):
    """Platt: SHAP of the recalibrated log-odds. Isotonic (a step map, not additive): SHAP
    of the stacker's log-odds before it, and the method says so."""
    import joblib

    from lungrisk.fusion.calibration import base_estimator

    calibration = {"val_size": 0.5, "methods": [method], "cv_folds": 3}
    cfg, _ = train_tabular_stages(tmp_path, make_clinical_df(), fusion_calibration=calibration)
    run = resolve_stage_run(cfg, "fusion")
    exp = explain_fusion(cfg, run)
    pipe = joblib.load(run.model_path)
    X = exp.features.rename(columns={"clinical": "prob_clinical", "ct": "prob_ct"})
    np.testing.assert_allclose(exp.probs, pipe.predict_proba(X)[:, 1])
    if method == "platt":
        assert "isotonic" not in exp.method
        np.testing.assert_allclose(exp.shap.margin, logit(exp.probs), rtol=1e-5, atol=1e-5)
    else:
        assert "before isotonic recalibration" in exp.method
        margin = base_estimator(pipe[-1]).decision_function(pipe[:-1].transform(X))
        np.testing.assert_allclose(exp.shap.margin, margin, rtol=1e-5, atol=1e-5)


# --- waterfalls, the explained Stage 1 model, wording ------------------------------------


def test_waterfalls_for_the_first_test_patients(trained, explained):
    cfg, _, _ = trained
    summary = json.loads((explained.run_dir / "importance.json").read_text())
    for model in ("clinical", "fusion"):
        table = pd.read_csv(explained.shap_paths[model], keep_default_na=False)
        drawn = table["waterfall_path"] != ""
        assert drawn.sum() == summary[model]["n_waterfall_plots"] == 20  # the default
        assert drawn.iloc[:20].all() and not drawn.iloc[20:].any()
        for path in table.loc[drawn, "waterfall_path"]:
            assert path.startswith(cfg["paths"]["explanations_dir"])
            assert Path(path).read_bytes()[:4] == b"\x89PNG"
            assert "S0" not in Path(path).name  # no patient IDs in file names
        assert summary[model]["interpretation"].startswith("Positive SHAP values are associated")
    reports = list(explained.run_dir.rglob("*"))
    assert not any("waterfall" in p.name or "summary" in p.name for p in reports)


@pytest.mark.parametrize(("n", "expected"), [(0, 0), (None, 75), (3, 3)])
def test_waterfall_count(trained, n, expected):
    cfg, results, df = trained
    cfg = {
        **cfg,
        "explain": {**cfg["explain"], "tabular_models": ["clinical"], "waterfall_max_patients": n},
    }
    result = explain_tabular(cfg, clinical_df=df)
    table = pd.read_csv(result.shap_paths["clinical"], keep_default_na=False)
    assert len(table) == len(results["clinical"].test_patients) == 75
    assert (table["waterfall_path"] != "").sum() == expected


@pytest.mark.parametrize("n", [-1, 2.5, "3", True])
def test_bad_waterfall_count_is_refused_before_a_run_starts(trained, n):
    cfg, _, _ = trained
    cfg = {**cfg, "explain": {**cfg["explain"], "waterfall_max_patients": n}}
    before = explain_runs(cfg)
    with pytest.raises(ValueError, match="waterfall_max_patients"):
        explain_tabular(cfg)
    assert explain_runs(cfg) == before


@pytest.fixture(scope="module")
def two_model_run(tmp_path_factory):
    """Stage 1 with logistic regression (primary) and XGBoost, which is saved too."""
    pytest.importorskip("xgboost")
    from lungrisk.clinical.train import train_clinical

    root = tmp_path_factory.mktemp("two_models")
    df = make_clinical_df()
    cfg, _ = train_tabular_stages(root, df)  # for the paths, split and explain settings
    stage1 = yaml.safe_load(
        next(
            (Path(cfg["paths"]["reports_dir"]) / "runs").glob("*_clinical_test/config.yaml")
        ).read_text()
    )
    stage1.pop("model")
    result = train_clinical(
        {
            **stage1,
            "run_name": "clinical_two_models",
            "models": {
                "logistic_regression": {"params": {}},
                "xgboost": {"params": {"n_estimators": 30, "max_depth": 2}},
            },
            "primary_model": "logistic_regression",
        }
    )
    explain_cfg = {
        **cfg,
        "explain": {
            **cfg["explain"],
            "clinical_run": result.run_dir.name,
            "tabular_models": ["clinical"],
            "clinical_model": "xgboost",
            "waterfall_max_patients": 2,
        },
    }
    return explain_cfg, result, df


def test_xgboost_explained_with_tree_shap_when_it_is_not_the_primary_model(two_model_run):
    cfg, stage1, df = two_model_run
    assert stage1.primary_model == "logistic_regression"
    result = explain_tabular(cfg, clinical_df=df)
    summary = json.loads((result.run_dir / "importance.json").read_text())["clinical"]
    assert summary["model_name"] == "xgboost"
    assert summary["method"].startswith("TreeSHAP (shap.TreeExplainer")
    table = pd.read_csv(result.shap_paths["clinical"], keep_default_na=False)
    shap_cols = [c for c in table.columns if c.startswith("shap_")]
    total = table["base_value"] + table[shap_cols].sum(axis=1)
    np.testing.assert_allclose(total, logit(table["prob"]), atol=1e-4)
    # These are the XGBoost model's probabilities, not the primary model's saved ones.
    saved = stage1.predictions_path
    primary = pd.read_csv(saved, dtype={"patient_id": str}).query("split == 'test'")
    assert not np.allclose(table["prob"], primary["prob"])
    assert (table["waterfall_path"] != "").sum() == 2

    primary_cfg = {**cfg, "explain": {**cfg["explain"], "clinical_model": "primary"}}
    again = json.loads(
        (explain_tabular(primary_cfg, clinical_df=df).run_dir / "importance.json").read_text()
    )
    assert again["clinical"]["model_name"] == "logistic_regression"
    assert again["clinical"]["method"] == "linear SHAP"


def test_unknown_clinical_model_is_refused_before_a_run_starts(two_model_run):
    cfg, _, df = two_model_run
    bad = {**cfg, "explain": {**cfg["explain"], "clinical_model": "mlp"}}
    before = explain_runs(cfg)
    with pytest.raises(ValueError, match="no saved model 'mlp'"):
        explain_tabular(bad, clinical_df=df)
    assert explain_runs(cfg) == before


def test_non_primary_model_must_reproduce_its_test_metrics(two_model_run, tmp_path):
    cfg, stage1, df = two_model_run
    metrics_path = stage1.run_dir / "metrics.json"
    original = metrics_path.read_text()
    metrics = json.loads(original)
    metrics["test_xgboost"]["auc"] -= 0.01
    metrics_path.write_text(json.dumps(metrics))
    try:
        before = explain_runs(cfg)
        with pytest.raises(ValueError, match="does not reproduce its saved test AUC"):
            explain_tabular(cfg, clinical_df=df)
        assert explain_runs(cfg) == before
    finally:
        metrics_path.write_text(original)


def test_outputs_say_associated_with_higher_predicted_risk(trained, explained, tmp_path, capsys):
    from lungrisk.explain.wording import HIGHER, forbidden_words

    text = (explained.run_dir / "importance.json").read_text()
    path = tmp_path / "explain.yaml"
    path.write_text(yaml.safe_dump(trained[0]))
    main(["--config", str(path)])
    text += capsys.readouterr().out
    assert HIGHER in text
    assert forbidden_words(text) == []
