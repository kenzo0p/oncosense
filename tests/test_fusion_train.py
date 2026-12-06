"""Stage 3 fusion training on synthetic Stage 1 / Stage 2 prediction files."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from conftest import write_split

from lungrisk.common.predictions import load_predictions
from lungrisk.common.splits import PatientLeakageError
from lungrisk.fusion.train import main, train_fusion

N = 400


def stage_file(path, split, ids, labels, signal, rng):
    """Write a prediction file: oof for train patients, test for test patients.

    Each stage sees the label through its own independent noise, so combining them helps.
    """
    shared = split.set_index("patient_id")["split"].reindex(ids)
    prob = 1 / (1 + np.exp(-(signal * (labels - 0.5) + rng.normal(size=len(ids)))))
    frame = pd.DataFrame(
        {
            "patient_id": ids,
            "split": np.where(shared == "train", "oof", "test"),
            "label": labels,
            "prob": prob,
        }
    )
    frame.to_csv(path, index=False)
    return path


@pytest.fixture
def setup(tmp_path):
    rng = np.random.default_rng(0)
    ids = np.array([f"F{i:04d}" for i in range(N)])
    labels = (rng.random(N) < 0.3).astype(int)
    cohort = pd.DataFrame({"patient_id": ids, "label": labels})
    split_file = write_split(tmp_path / "splits.csv", cohort, seed=1)
    split = pd.read_csv(split_file, dtype={"patient_id": str})
    pred_dir = tmp_path / "predictions"
    pred_dir.mkdir()
    has_ct = rng.random(N) < 0.8  # not every patient has a CT scan
    stage_file(pred_dir / "20261201-100000_clin_clinical.csv", split, ids, labels, 2.0, rng)
    stage_file(pred_dir / "20261201-110000_ct_ct.csv", split, ids[has_ct], labels[has_ct], 2.0, rng)
    cfg = {
        "seed": 5,
        "run_name": "fusion_test",
        "paths": {
            "reports_dir": str(tmp_path / "reports"),
            "models_dir": str(tmp_path / "models"),
            "predictions_dir": str(pred_dir),
        },
        "data": {"patient_col": "patient_id", "label_col": "label"},
        "split": {"file": str(split_file), "test_size": 0.25, "stratify": True},
        "evaluation": {"n_bootstrap": 200, "ci_level": 0.95, "calibration_bins": 5},
        "fusion": {"strategy": "late", "inputs": {"clinical": "latest", "ct": "latest"}},
        "cv": {"n_splits": 3},
        "model": {"type": "logistic_regression", "params": {}},
    }
    return {"cfg": cfg, "split": split, "ids": ids, "labels": labels, "has_ct": has_ct}


def runs(cfg):
    root = Path(cfg["paths"]["reports_dir"]) / "runs"
    return list(root.iterdir()) if root.exists() else []


def test_end_to_end_reports_fusion_and_each_input_on_the_same_patients(setup):
    cfg, split, ct_ids = setup["cfg"], setup["split"], setup["ids"][setup["has_ct"]]
    result = train_fusion(cfg)

    test_ids = set(split.loc[split.split == "test", "patient_id"])
    assert result.test_patients == test_ids & set(ct_ids)
    assert result.train_patients == set(ct_ids) - test_ids
    assert result.train_patients.isdisjoint(result.test_patients)

    metrics = json.loads((result.run_dir / "metrics.json").read_text())
    evaluations = ["cv_oof", "test"] + [
        f"{s}_{m}_only" for s in ("cv_oof", "test") for m in ("clinical", "ct")
    ]
    for name in evaluations:
        m = metrics[name]
        assert m["auc_ci_low"] <= m["auc"] <= m["auc_ci_high"]
        assert 0 <= m["brier"] <= 1
        assert (result.run_dir / "figures" / f"calibration_{name}.png").exists()
    assert metrics["test"]["n"] == metrics["test_ct_only"]["n"] == len(result.test_patients)
    assert metrics["cv_oof"]["n"] == metrics["cv_oof_clinical_only"]["n"]

    for split_name in ("cv_oof", "test"):
        for stage in ("clinical", "ct"):
            d = metrics["auc_difference"][split_name][f"fusion_minus_{stage}"]
            expected = metrics[split_name]["auc"] - metrics[f"{split_name}_{stage}_only"]["auc"]
            assert d["delta"] == pytest.approx(expected)
            assert d["ci_low"] <= d["delta"] <= d["ci_high"]
    # Two independent, equally informative inputs: fusion beats each one on test.
    assert all(d.delta > 0 for d in result.test_auc_differences.values())
    assert all(c > 0 for c in result.coefficients.values())


def test_artifacts_model_and_predictions(setup):
    cfg = setup["cfg"]
    result = train_fusion(cfg)
    artifacts = json.loads((result.run_dir / "artifacts.json").read_text())
    assert artifacts["inputs"] == {k: str(v) for k, v in result.input_paths.items()}
    assert set(artifacts["coefficients"]) == {"logit(prob_clinical)", "logit(prob_ct)"}
    assert sum(artifacts["input_patients"]["clinical"].values()) == N

    assert str(result.model_path).startswith(cfg["paths"]["models_dir"])
    preds = load_predictions(result.predictions_path, patient_col="patient_id", label_col="label")
    assert result.predictions_path.name == f"{result.run_dir.name}_fusion.csv"
    assert set(preds.loc[preds.split == "test", "patient_id"]) == result.test_patients
    assert set(preds.loc[preds.split == "oof", "patient_id"]) == result.train_patients

    # The saved model reproduces the saved test predictions from the input probabilities.
    model = joblib.load(result.model_path)
    clin = load_predictions(
        result.input_paths["clinical"], patient_col="patient_id", label_col="label"
    )
    ct = load_predictions(result.input_paths["ct"], patient_col="patient_id", label_col="label")
    test = preds[preds.split == "test"].set_index("patient_id")
    X = pd.DataFrame(
        {
            "prob_clinical": clin.set_index("patient_id")["prob"].reindex(test.index),
            "prob_ct": ct.set_index("patient_id")["prob"].reindex(test.index),
        }
    )
    np.testing.assert_allclose(model.predict_proba(X)[:, 1], test["prob"], rtol=1e-6)


def test_no_patient_ids_in_reports(setup):
    cfg = setup["cfg"]
    result = train_fusion(cfg)
    text = "".join(p.read_text() for p in result.run_dir.glob("*.json"))
    text += (result.run_dir / "run.log").read_text()
    text += (result.run_dir / "config.yaml").read_text()
    assert "F0" not in text


def test_same_seed_same_results(setup):
    cfg = setup["cfg"]
    a, b = train_fusion(cfg), train_fusion(cfg)
    assert a.cv_metrics == b.cv_metrics
    assert a.test_metrics == b.test_metrics
    assert a.test_auc_differences == b.test_auc_differences


def test_latest_input_is_the_newest_run_and_a_path_pins_one(setup):
    cfg, pred_dir = setup["cfg"], Path(setup["cfg"]["paths"]["predictions_dir"])
    older = stage_file(
        pred_dir / "20261130-100000_old_clinical.csv",
        setup["split"],
        setup["ids"],
        setup["labels"],
        0.0,  # uninformative
        np.random.default_rng(9),
    )
    result = train_fusion(cfg)
    assert result.input_paths["clinical"].name == "20261201-100000_clin_clinical.csv"

    pinned = {
        **cfg,
        "fusion": {**cfg["fusion"], "inputs": {"clinical": str(older), "ct": "latest"}},
    }
    result = train_fusion(pinned)
    assert result.input_paths["clinical"] == older
    artifacts = json.loads((result.run_dir / "artifacts.json").read_text())
    assert artifacts["inputs"]["clinical"] == str(older)


def test_missing_pinned_input(setup):
    cfg = setup["cfg"]
    missing = {
        **cfg,
        "fusion": {**cfg["fusion"], "inputs": {"clinical": "nope.csv", "ct": "latest"}},
    }
    with pytest.raises(FileNotFoundError, match=r"nope\.csv"):
        train_fusion(missing)
    assert runs(cfg) == []


def test_label_disagreement_between_inputs_is_refused(setup):
    cfg = setup["cfg"]
    path = Path(cfg["paths"]["predictions_dir"]) / "20261201-110000_ct_ct.csv"
    frame = pd.read_csv(path, dtype={"patient_id": str})
    frame.loc[0, "label"] = 1 - frame.loc[0, "label"]
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="different labels"):
        train_fusion(cfg)
    assert runs(cfg) == []


def test_input_made_with_another_split_is_refused_before_a_run_starts(setup, tmp_path):
    cfg, split = setup["cfg"], setup["split"]
    flipped = split.assign(split=np.where(split["split"] == "train", "test", "train"))
    path = stage_file(
        tmp_path / "other_ct.csv",
        flipped,
        setup["ids"],
        setup["labels"],
        2.0,
        np.random.default_rng(3),
    )
    bad = {**cfg, "fusion": {**cfg["fusion"], "inputs": {"clinical": "latest", "ct": str(path)}}}
    with pytest.raises(PatientLeakageError, match="disagree with the shared split"):
        train_fusion(bad)
    assert runs(cfg) == []


def test_needs_both_classes_in_train_and_test(setup):
    cfg = setup["cfg"]
    pred_dir = Path(cfg["paths"]["predictions_dir"])
    for f in pred_dir.glob("*.csv"):
        frame = pd.read_csv(f, dtype={"patient_id": str})
        frame.loc[frame.split == "test", "label"] = 0
        frame.to_csv(f, index=False)
    with pytest.raises(ValueError, match="both classes"):
        train_fusion(cfg)
    assert runs(cfg) == []


@pytest.mark.parametrize(
    ("change", "error", "match"),
    [
        (lambda c: c["fusion"].update(strategy="intermediate"), ValueError, "strategy"),
        (lambda c: c["fusion"].update(inputs={"clinical": "latest"}), ValueError, "at least two"),
        (
            lambda c: c["fusion"].update(inputs={"clinical": "latest", "fusion": "latest"}),
            ValueError,
            "itself",
        ),
        (lambda c: c["paths"].pop("predictions_dir"), ValueError, "predictions_dir"),
        (lambda c: c.update(model={"type": "xgboost"}), ValueError, "model.type"),
        (lambda c: c["split"].update(file="none.csv"), FileNotFoundError, "make split"),
    ],
)
def test_config_errors(setup, change, error, match):
    cfg = setup["cfg"]
    cfg = json.loads(json.dumps(cfg))  # deep copy
    change(cfg)
    with pytest.raises(error, match=match):
        train_fusion(cfg)
    assert runs(cfg) == []


def test_cli(setup, tmp_path, capsys):
    cfg = setup["cfg"]
    path = tmp_path / "fusion.yaml"
    path.write_text(yaml.safe_dump(cfg))
    main(["--config", str(path)])
    out = capsys.readouterr().out
    assert "Test: fusion" in out and "95% CI" in out and "fusion - ct" in out
