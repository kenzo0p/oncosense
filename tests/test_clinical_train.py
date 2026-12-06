import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from conftest import FAKE_PLCOM2012, make_schema_cohort, stage1_cfg

from lungrisk.clinical.features import SchemaError
from lungrisk.clinical.plco import PLCOm2012NotSet
from lungrisk.clinical.train import main, train_clinical
from lungrisk.common.cohort_split import load_split
from lungrisk.common.predictions import check_against_split, load_predictions


def test_end_to_end_writes_required_reports(clinical_df, clinical_cfg):
    result = train_clinical(clinical_cfg, df=clinical_df)

    assert result.train_patients.isdisjoint(result.test_patients)
    assert len(result.train_patients | result.test_patients) == len(clinical_df)

    metrics = json.loads((result.run_dir / "metrics.json").read_text())
    for split in ("cv_oof", "test"):
        m = metrics[split]
        assert m["auc_ci_low"] <= m["auc"] <= m["auc_ci_high"]
        assert 0 <= m["brier"] <= 1
        assert (result.run_dir / "figures" / f"calibration_{split}.png").exists()
    assert metrics["cv_oof"]["n"] == len(result.train_patients)
    assert metrics["test"]["n"] == len(result.test_patients)
    assert result.test_metrics.auc > 0.7  # num_signal is strongly informative

    assert (result.run_dir / "config.yaml").exists()
    artifacts = json.loads((result.run_dir / "artifacts.json").read_text())
    assert artifacts["features"] == ["num_signal", "num_noise", "cat_a"]


def test_no_patient_ids_written_to_reports(clinical_df, clinical_cfg):
    result = train_clinical(clinical_cfg, df=clinical_df)
    text = "".join(p.read_text() for p in result.run_dir.glob("*.json"))
    text += (result.run_dir / "run.log").read_text()
    assert not any(pid in text for pid in clinical_df["patient_id"])


def test_saved_model_reloads_and_matches(clinical_df, clinical_cfg):
    result = train_clinical(clinical_cfg, df=clinical_df)
    assert str(result.model_path).startswith(clinical_cfg["paths"]["models_dir"])
    model = joblib.load(result.model_path)
    X = clinical_df[["num_signal", "num_noise", "cat_a"]]
    proba = model.predict_proba(X)[:, 1]
    assert proba.shape == (len(clinical_df),)


def test_predictions_file_for_stage3(clinical_df, clinical_cfg):
    result = train_clinical(clinical_cfg, df=clinical_df)
    assert str(result.predictions_path).startswith(clinical_cfg["paths"]["predictions_dir"])
    assert result.predictions_path.name == f"{result.run_dir.name}_clinical.csv"
    preds = load_predictions(result.predictions_path, patient_col="patient_id", label_col="label")
    assert set(preds.loc[preds.split == "oof", "patient_id"]) == result.train_patients
    assert set(preds.loc[preds.split == "test", "patient_id"]) == result.test_patients
    split = load_split(clinical_cfg["split"]["file"], patient_col="patient_id")
    check_against_split(preds, split, patient_col="patient_id")

    # oof rows reproduce the cv_oof metrics; test rows come from the saved final model.
    metrics = json.loads((result.run_dir / "metrics.json").read_text())
    assert metrics["cv_oof"]["n"] == int((preds.split == "oof").sum())
    test = preds[preds.split == "test"].set_index("patient_id")
    X = clinical_df.set_index("patient_id").loc[test.index, ["num_signal", "num_noise", "cat_a"]]
    np.testing.assert_allclose(
        joblib.load(result.model_path).predict_proba(X)[:, 1], test["prob"], rtol=1e-6
    )
    artifacts = json.loads((result.run_dir / "artifacts.json").read_text())
    assert artifacts["predictions_path"] == str(result.predictions_path)


def test_same_seed_same_results(clinical_df, clinical_cfg):
    a = train_clinical(clinical_cfg, df=clinical_df)
    b = train_clinical(clinical_cfg, df=clinical_df)
    assert a.test_patients == b.test_patients
    assert a.cv_metrics == b.cv_metrics
    assert a.test_metrics == b.test_metrics


def test_xgboost_variant(clinical_df, clinical_cfg):
    pytest.importorskip("xgboost")
    cfg = {**clinical_cfg, "model": {"type": "xgboost", "params": {"n_estimators": 20}}}
    result = train_clinical(cfg, df=clinical_df)
    assert np.isfinite(result.test_metrics.auc)


def test_cli_reads_config_and_data(tmp_path, clinical_df, clinical_cfg, capsys):
    import yaml

    csv = tmp_path / "clinical.csv"
    clinical_df.to_csv(csv, index=False)
    cfg = {**clinical_cfg, "data": {**clinical_cfg["data"], "clinical_path": str(csv)}}
    cfg_path = tmp_path / "clinical.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    main(["--config", str(cfg_path)])
    out = capsys.readouterr().out
    assert "test" in out and "logistic_regression" in out
    assert "Primary model: logistic_regression" in out and "95% CI" in out


def test_refuses_to_train_without_features(clinical_df, clinical_cfg):
    cfg = {**clinical_cfg, "features": {"numeric": [], "categorical": []}}
    with pytest.raises(ValueError, match="No features"):
        train_clinical(cfg, df=clinical_df)


def test_uses_the_shared_split_file(clinical_df, clinical_cfg):
    split = pd.read_csv(clinical_cfg["split"]["file"])
    result = train_clinical(clinical_cfg, df=clinical_df)
    assert result.test_patients == set(split.loc[split["split"] == "test", "patient_id"])
    assert result.train_patients == set(split.loc[split["split"] == "train", "patient_id"])


def test_missing_or_incomplete_split_fails_before_creating_a_run(
    tmp_path, clinical_df, clinical_cfg
):
    runs = Path(clinical_cfg["paths"]["reports_dir"]) / "runs"
    no_file = {**clinical_cfg, "split": {**clinical_cfg["split"], "file": str(tmp_path / "x.csv")}}
    with pytest.raises(FileNotFoundError, match="make split"):
        train_clinical(no_file, df=clinical_df)
    extra = pd.concat([clinical_df, clinical_df.iloc[[0]].assign(patient_id="NEW")])
    with pytest.raises(ValueError, match="not in the split file"):
        train_clinical(clinical_cfg, df=extra)
    assert not runs.exists() or not any(runs.iterdir())


# --- Stage 1 on schema fields: three models, recalibration, PLCOm2012 -------------------


@pytest.fixture(scope="module")
def schema_cohort():
    return make_schema_cohort()


@pytest.fixture(scope="module")
def stage1(tmp_path_factory, schema_cohort):
    pytest.importorskip("xgboost")
    root = tmp_path_factory.mktemp("stage1")
    cfg = stage1_cfg(root, schema_cohort)
    return cfg, train_clinical(cfg, df=schema_cohort)


def test_split_is_70_15_15_by_patient(stage1, schema_cohort):
    _, result = stage1
    n = len(schema_cohort)
    val, test = result.val_patients, result.test_patients
    train = result.train_patients - val
    assert len(val) == pytest.approx(0.15 * n, abs=2)  # stratified rounding per class
    assert len(test) == pytest.approx(0.15 * n, abs=2)
    assert len(train) + len(val) + len(test) == n
    assert train.isdisjoint(val) and train.isdisjoint(test) and val.isdisjoint(test)
    y = schema_cohort.set_index("patient_id")["label"]
    for part in (train, val, test):  # stratified
        assert y[list(part)].mean() == pytest.approx(y.mean(), abs=0.03)
    artifacts = json.loads((result.run_dir / "artifacts.json").read_text())
    assert (artifacts["n_train_patients"], artifacts["n_val_patients"]) == (len(train), len(val))


def test_every_model_and_plcom2012_in_one_table(stage1):
    cfg, result = stage1
    table = result.comparison
    expected = {
        "logistic_regression",
        "xgboost",
        "mlp",
        "logistic_regression_recalibrated",
        "xgboost_recalibrated",
        "mlp_recalibrated",
        "plcom2012",
    }
    for split in ("val", "test"):
        rows = table[table["split"] == split]
        assert set(rows["model"]) == expected
        assert rows["n"].nunique() == 1  # every model on the same patients
    assert (table["n_not_applicable"] == 0).all()  # the synthetic cohort smokes
    assert table["primary"].sum() == 2  # one primary model, val and test rows

    copy = Path(cfg["evaluation"]["comparison_csv"])
    saved = pd.read_csv(copy)
    assert len(saved) == 14 and {"auc_ci_low", "brier", "calibration_slope"} <= set(saved)
    pd.testing.assert_frame_equal(saved, pd.read_csv(result.run_dir / "stage1_metrics.csv"))
    metrics = json.loads((result.run_dir / "metrics.json").read_text())
    for name in expected:
        for split in ("val", "test"):
            assert (result.run_dir / "figures" / f"calibration_{split}_{name}.png").exists()
            assert metrics[f"{split}_{name}"]["n_bootstrap"] == 100


def test_plcom2012_row_uses_the_configured_equation(stage1, schema_cohort):
    from sklearn.metrics import roc_auc_score

    from lungrisk.clinical.plco import PLCOm2012

    cfg, result = stage1
    test = schema_cohort[schema_cohort["patient_id"].isin(result.test_patients)]
    p = PLCOm2012.load(cfg["plcom2012"]["config"]).probability(test)
    row = result.comparison.query("split == 'test' and model == 'plcom2012'").iloc[0]
    assert row["auc"] == pytest.approx(roc_auc_score(test["label"], p))


def test_class_weights_overpredict_and_recalibration_fixes_it(stage1, schema_cohort):
    _, result = stage1
    val = result.comparison[result.comparison["split"] == "val"].set_index("model")
    for name in ("logistic_regression", "xgboost", "mlp"):
        assert val.loc[name, "calibration_intercept"] < -0.5  # weighted: risk overestimated
        # Platt scaling was fitted on these patients: calibrated by construction there.
        assert val.loc[f"{name}_recalibrated", "calibration_intercept"] == pytest.approx(
            0, abs=1e-3
        )
        assert val.loc[f"{name}_recalibrated", "calibration_slope"] == pytest.approx(1, abs=1e-3)
        assert val.loc[f"{name}_recalibrated", "auc"] == pytest.approx(val.loc[name, "auc"])


def test_primary_model_is_saved_and_feeds_stage3(stage1, schema_cohort):
    from lungrisk.clinical.model import PlattCalibrated

    _, result = stage1
    assert result.primary_model in ("logistic_regression_recalibrated", "xgboost_recalibrated")
    model = joblib.load(result.model_path)
    assert isinstance(model.named_steps["model"], PlattCalibrated)
    val = result.comparison[result.comparison["split"] == "val"].set_index("model")["auc"]
    assert val[result.primary_model] == max(
        val["logistic_regression_recalibrated"], val["xgboost_recalibrated"]
    )
    artifacts = json.loads((result.run_dir / "artifacts.json").read_text())
    assert artifacts["model_type"] == result.primary_model
    assert len(artifacts["model_paths"]) == 6
    assert all(Path(p).exists() for p in artifacts["model_paths"].values())

    preds = load_predictions(result.predictions_path, patient_col="patient_id", label_col="label")
    assert set(preds.loc[preds.split == "oof", "patient_id"]) == result.train_patients
    assert set(preds.loc[preds.split == "test", "patient_id"]) == result.test_patients
    assert preds["prob"].between(0, 1).all()


def test_no_patient_ids_in_stage1_reports(stage1, schema_cohort):
    cfg, result = stage1
    files = [
        *result.run_dir.glob("*.json"),
        *result.run_dir.glob("*.csv"),
        result.run_dir / "run.log",
    ]
    files.append(Path(cfg["evaluation"]["comparison_csv"]))
    text = "".join(p.read_text() for p in files)
    assert not any(pid in text for pid in schema_cohort["patient_id"])


def test_a_new_data_source_needs_config_only(tmp_path, schema_cohort, stage1):
    """The same people under another dataset's column names and codes give the same table."""
    pytest.importorskip("xgboost")
    cfg, result = stage1
    renamed = {c: c.upper() for c in schema_cohort.columns}
    raw = schema_cohort.rename(columns=renamed).assign(
        SEX=schema_cohort["sex"].map({"male": 1, "female": 2})
    )
    mapped_cfg = {
        **cfg,
        "paths": {k: str(tmp_path / k) for k in cfg["paths"]},
        "evaluation": {**cfg["evaluation"], "comparison_csv": str(tmp_path / "s1.csv")},
        "data": {
            **cfg["data"],
            "columns": renamed,
            "values": {"sex": {1: "male", 2: "female"}},
        },
    }
    other = train_clinical(mapped_cfg, df=raw)
    pd.testing.assert_frame_equal(other.comparison, result.comparison)


@pytest.mark.parametrize(
    ("change", "error", "match"),
    [
        ({"primary_model": "mlp"}, ValueError, "Stage 4"),
        ({"primary_model": "svm"}, ValueError, "not one of the models"),
        (
            {"primary_model": "xgboost_recalibrated", "recalibrate": None},
            ValueError,
            "needs `recalibrate`",
        ),
        ({"recalibrate": "isotonic"}, ValueError, "recalibrate"),
        ({"class_weight": "smote"}, ValueError, "class_weight"),
        ({"models": {"mlp": {}}}, ValueError, "auto"),
        ({"split": {"test_size": 0.15}}, ValueError, "val_size"),
        ({"schema": {"ranges": {"bmi": [None, None]}}}, SchemaError, "cited source"),
    ],
)
def test_bad_settings_fail_before_a_run(tmp_path, schema_cohort, change, error, match):
    cfg = {**stage1_cfg(tmp_path, schema_cohort), **change}
    if "split" in change:
        cfg["split"] = {**change["split"], "file": str(tmp_path / "splits.csv")}
    with pytest.raises(error, match=match):
        train_clinical(cfg, df=schema_cohort)
    assert not (tmp_path / "reports").exists()


def test_plcom2012_without_coefficients_fails_before_a_run(tmp_path, schema_cohort):
    import yaml

    unset = tmp_path / "unset.yaml"
    unset.write_text(yaml.safe_dump({**FAKE_PLCOM2012, "intercept": None}), encoding="utf-8")
    cfg = stage1_cfg(tmp_path, schema_cohort, plcom2012={"config": str(unset)})
    with pytest.raises(PLCOm2012NotSet, match="intercept"):
        train_clinical(cfg, df=schema_cohort)
    assert not (tmp_path / "reports").exists()


def test_val_size_too_large(tmp_path, schema_cohort):
    cfg = stage1_cfg(tmp_path, schema_cohort)
    cfg["split"]["val_size"] = 0.9
    with pytest.raises(ValueError, match="val_size"):
        train_clinical(cfg, df=schema_cohort)
