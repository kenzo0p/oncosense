import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from lungrisk.clinical.train import main, train_clinical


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
    assert "Test" in out
    assert "95% CI" in out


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
