"""The REST API end to end, on trained synthetic runs of all three stages (no real data)."""

import base64
import json
import logging
import math
from pathlib import Path

import pandas as pd
import pytest
import yaml
from conftest import (
    make_clinical_df,
    make_schema_cohort,
    request_features,
    stage1_cfg,
    train_tabular_stages,
)
from fastapi.testclient import TestClient

from api.main import CONFIG_ENV, create_app, serving_notice
from lungrisk.clinical.plco import HORIZON_YEARS, PLCOm2012
from lungrisk.clinical.train import train_clinical
from lungrisk.common.predictions import load_predictions
from lungrisk.explain.wording import HIGHER, LOWER, SHAP_INTERPRETATION, forbidden_words
from lungrisk.serving.common import DISCLAIMER
from lungrisk.serving.ct_service import PROB_TOLERANCE

FEATURES = ["num_signal", "num_noise", "cat_a"]
PNG = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def api(served_stages):
    cfg, info = served_stages
    with TestClient(create_app(cfg)) as client:
        yield client, info


def saved(info, stage):
    return load_predictions(
        info[stage].predictions_path, patient_col="patient_id", label_col="label"
    ).set_index("patient_id")


def logit(p):
    return math.log(p / (1 - p))


def test_health_lists_every_stage_with_the_disclaimer(api):
    client, info = api
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["disclaimer"] == DISCLAIMER
    assert "not for clinical use" in DISCLAIMER
    assert body["notice"] is None  # serving.notice is not set
    for stage in ("clinical", "ct", "fusion"):
        assert body["models"][stage] == {
            "available": True,
            "run": info[stage].run_dir.name,
            "reason": None,
        }
    assert body["models"]["ctnodule"]["reason"] == "serving.ctnodule_run is null"


def test_models_describe_inputs_runs_and_metrics(api):
    client, info = api
    models = client.get("/models").json()["models"]
    assert [f["name"] for f in models["clinical"]["inputs"]] == FEATURES
    assert models["clinical"]["model_type"] == "XGBClassifier"
    for stage in ("clinical", "ct", "fusion"):
        assert models[stage]["verified"] is True
        test = models[stage]["metrics"]["test"]
        assert {"auc", "auc_ci_low", "auc_ci_high", "brier", "n"} <= set(test)
    assert models["ct"]["upload"]["max_upload_mb"] == 1
    assert models["ct"]["preprocess"]["lung_mask"] is False
    assert models["fusion"]["input_runs"] == {
        "clinical": info["clinical"].run_dir.name,
        "ct": info["ct"].run_dir.name,
    }
    assert "fusion_minus_ct" in models["fusion"]["metrics"]["auc_difference"]["test"]


def test_raw_inputs_reproduce_every_stages_saved_test_predictions(api):
    """Clinical values and a raw scan in; each stage's saved test probability out."""
    client, info = api
    preds = {s: saved(info, s) for s in ("clinical", "ct", "fusion")}
    table = info["clinical_df"].set_index("patient_id")
    test_ids = preds["fusion"].query("split == 'test'").index[:3]
    for pid in test_ids:
        features = request_features(table.loc[pid], FEATURES)
        clinical = client.post("/predict/clinical", json={"features": features}).json()
        with open(info["scans"][pid], "rb") as f:
            ct = client.post("/predict/ct/scan", files={"files": ("scan.nii.gz", f)}).json()
        probs = {"clinical": clinical["probability"], "ct": ct["probability"]}
        fusion = client.post("/predict/fusion", json={"probabilities": probs}).json()

        assert clinical["probability"] == pytest.approx(preds["clinical"].loc[pid, "prob"])
        assert ct["probability"] == pytest.approx(preds["ct"].loc[pid, "prob"], abs=PROB_TOLERANCE)
        assert fusion["probability"] == pytest.approx(
            preds["fusion"].loc[pid, "prob"], abs=PROB_TOLERANCE
        )
        for body, stage in ((clinical, "clinical"), (ct, "ct"), (fusion, "fusion")):
            assert body["stage"] == stage and body["run"] == info[stage].run_dir.name
            assert body["verified"] is True and body["disclaimer"] == DISCLAIMER
        assert ct["contributions"] is None
        for body in (clinical, fusion):
            assert body["contributions_unit"] == "SHAP value, log-odds"
            total = body["base_value"] + sum(body["contributions"].values())
            assert total == pytest.approx(logit(body["probability"]), abs=1e-4)


def test_explain_false_omits_contributions(api):
    client, _ = api
    body = {"features": {"num_signal": 0.5, "num_noise": None, "cat_a": "y"}, "explain": False}
    out = client.post("/predict/clinical", json=body).json()
    assert 0 < out["probability"] < 1 and out["contributions"] is None


GOOD = {"num_signal": 0.5, "num_noise": 0.1, "cat_a": "x"}


def test_clinical_response_lists_the_top_factors_in_words_and_the_waterfall(api):
    client, _ = api
    out = client.post("/predict/clinical", json={"features": GOOD}).json()
    factors = out["top_factors"]
    assert [f["feature"] for f in factors] == sorted(
        out["contributions"], key=lambda k: -abs(out["contributions"][k])
    )
    for f in factors:
        assert f["shap"] == pytest.approx(out["contributions"][f["feature"]])
        assert f["direction"] == ("higher" if f["shap"] > 0 else "lower")
        assert f["text"].endswith(HIGHER if f["shap"] > 0 else LOWER)
        assert not forbidden_words(f["text"])
    assert {f["value"] for f in factors} >= {"0.5", "x"}  # the values sent
    assert out["interpretation"] == SHAP_INTERPRETATION
    assert base64.b64decode(out["waterfall_png"]).startswith(PNG)

    one = client.post("/predict/clinical", json={"features": GOOD, "top_k": 1}).json()
    assert [f["feature"] for f in one["top_factors"]] == [factors[0]["feature"]]
    plain = client.post("/predict/clinical", json={"features": GOOD, "figure": False}).json()
    assert plain["waterfall_png"] is None and plain["top_factors"] == factors
    none = client.post("/predict/clinical", json={"features": GOOD, "explain": False}).json()
    assert none["top_factors"] is None and none["waterfall_png"] is None


def test_clinical_run_without_plcom2012_says_why(api):
    client, _ = api
    out = client.post("/predict/clinical", json={"features": GOOD}).json()
    assert out["plcom2012"]["probability"] is None
    assert "not compared with PLCOm2012" in out["plcom2012"]["note"]
    assert out["plcom2012"]["horizon_years"] == HORIZON_YEARS
    assert "doi:10.1056/NEJMoa1211776" in out["plcom2012"]["source"]


def test_validation_errors_are_listed_in_words(api):
    client, _ = api
    body = {"features": {**GOOD, "cat_a": ["x"]}, "top_k": "many", "other": 1}
    out = client.post("/predict/clinical", json=body).json()
    assert sorted(out["errors"]) == [
        "features.cat_a: must be a number, text or null, not list",
        "other: Extra inputs are not permitted",
        "top_k: Input should be a valid integer, unable to parse string as an integer",
    ]
    assert out["disclaimer"] == DISCLAIMER and out["code"] == "validation_error"
    assert out["detail"] == "; ".join(out["errors"])  # one text, no input echoed
    assert "many" not in out["detail"]


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ({"features": {**GOOD, "num_signal": True}}, "must be a number, text or null, not bool"),
        ({"features": {**GOOD, "cat_a": ["x"]}}, "must be a number, text or null, not list"),
        ({"features": GOOD, "extra": 1}, "Extra inputs"),
        ({"features": [0.5, 0.1, "x"]}, "valid dictionary"),
        ({"features": {"num_signal": 0.5}}, "Missing feature"),
        ({"features": {**GOOD, "age": 50}}, "Unknown feature"),
        ({"features": GOOD, "top_k": 0}, "greater than or equal to 1"),
        ({"features": GOOD, "top_k": 21}, "less than or equal to 20"),
    ],
)
def test_clinical_input_errors_are_422(api, body, match):
    client, _ = api
    r = client.post("/predict/clinical", json=body)
    assert r.status_code == 422 and match in str(r.json()["detail"])
    assert r.json()["disclaimer"] == DISCLAIMER


def test_non_finite_json_numbers_are_422(api):
    client, _ = api
    raw = b'{"features": {"num_signal": NaN, "num_noise": 0.1, "cat_a": "x"}}'
    r = client.post("/predict/clinical", content=raw, headers={"content-type": "application/json"})
    assert r.status_code == 422 and "finite" in r.json()["detail"]


@pytest.mark.parametrize(
    ("probabilities", "match"),
    [
        ({"clinical": 0.2}, "one probability"),
        ({"clinical": 1.5, "ct": 0.2}, "[0, 1]"),
        ({"clinical": True, "ct": 0.2}, "valid"),
        ({"clinical": "0.2", "ct": 0.2}, "valid"),
    ],
)
def test_fusion_input_errors_are_422(api, probabilities, match):
    client, _ = api
    r = client.post("/predict/fusion", json={"probabilities": probabilities})
    assert r.status_code == 422 and match in str(r.json()["detail"])


@pytest.mark.parametrize(
    ("filename", "data", "status", "match"),
    [
        ("scan.png", b"x", 415, "Unsupported file type"),
        ("scan.nii.gz", b"junk", 422, "Could not read"),
        ("scan.zip", b"junk", 422, "unpack"),
        ("scan.nii", b"0" * (3 << 20), 413, "larger than"),  # refused before reading
        ("scan.nii", b"0" * (3 << 19), 413, "larger than"),  # counted while saving
    ],
)
def test_ct_upload_errors(api, filename, data, status, match):
    client, _ = api
    r = client.post("/predict/ct/scan", files={"files": (filename, data)})
    assert r.status_code == status and match in r.json()["detail"]
    assert r.json()["disclaimer"] == DISCLAIMER


def test_ct_upload_needs_a_file(api):
    client, _ = api
    r = client.post("/predict/ct/scan")
    assert r.status_code == 422 and r.json()["errors"] == ["files: Field required"]


def test_calibration_plot_is_served(api):
    client, _ = api
    for stage in ("clinical", "ct", "fusion"):
        r = client.get(f"/models/{stage}/calibration")
        assert r.status_code == 200 and r.content.startswith(PNG)
    assert client.get("/models/other/calibration").status_code == 422


def test_inputs_and_file_names_are_not_logged(api, caplog):
    client, info = api
    pid = next(iter(info["scans"]))
    with caplog.at_level(logging.DEBUG):
        client.post("/predict/clinical", json={"features": {**GOOD, "num_signal": 0.123456789}})
        with open(info["scans"][pid], "rb") as f:
            client.post("/predict/ct/scan", files={"files": ("Jane Doe 1970.nii.gz", f)})
        client.post("/predict/ct/scan", files={"files": ("Jane Doe 1970.nii.gz", b"junk")})
    assert "0.123456789" not in caplog.text and "Jane Doe" not in caplog.text


# --- without the CT stage (no worker) ------------------------------------------------


def serving_cfg(cfg, **runs):
    settings = {"clinical_run": "latest", "ct_run": None, "fusion_run": "latest", **runs}
    return {**cfg, "serving": {**settings, "background_size": 50}}


def test_unavailable_stages_answer_503_with_the_reason(tmp_path, monkeypatch):
    cfg, _ = train_tabular_stages(tmp_path, make_clinical_df())
    path = tmp_path / "serving.yaml"
    path.write_text(yaml.safe_dump(serving_cfg(cfg, clinical_run=None)))
    monkeypatch.setenv(CONFIG_ENV, str(path))
    with TestClient(create_app()) as client:  # config file named by the environment
        status = client.get("/health").json()["models"]
        assert status["clinical"]["reason"] == "serving.clinical_run is null"
        assert status["ct"]["reason"] == "serving.ct_run is null"
        assert "no clinical model is served" in status["fusion"]["reason"]
        r = client.post("/predict/clinical", json={"features": GOOD})
        assert r.status_code == 503 and "serving.clinical_run is null" in r.json()["detail"]
        assert r.json()["disclaimer"] == DISCLAIMER
        assert client.post("/predict/ct/scan", files={"files": ("a.nii", b"x")}).status_code == 503
        nodules = {"nodules": '[{"x": 0, "y": 0, "z": 0}]'}
        r = client.post("/predict/ct", files={"files": ("a.nii", b"x")}, data=nodules)
        assert r.status_code == 503 and "ctnodule" in r.json()["detail"]
        assert client.get("/models/fusion/calibration").status_code == 503
        assert client.get("/models").json()["models"]["fusion"]["available"] is False


def test_fusion_is_only_served_with_the_input_runs_it_was_trained_on(tmp_path):
    cfg, results = train_tabular_stages(tmp_path, make_clinical_df())
    first = results["clinical"].run_dir.name
    newer = train_clinical(
        yaml.safe_load((results["clinical"].run_dir / "config.yaml").read_text())
    )
    assert newer.run_dir.name != first
    with TestClient(create_app(serving_cfg(cfg))) as client:
        status = client.get("/health").json()["models"]
        assert status["clinical"]["run"] == newer.run_dir.name
        assert f"set serving.clinical_run: {first}" in status["fusion"]["reason"]
    with TestClient(create_app(serving_cfg(cfg, clinical_run=first))) as client:
        status = client.get("/health").json()["models"]
        assert status["clinical"]["run"] == first
        assert "no ct model is served" in status["fusion"]["reason"]


def test_a_serving_notice_is_in_every_answer(tmp_path):
    cfg, _ = train_tabular_stages(tmp_path, make_clinical_df())
    notice = "SYNTHETIC DEMO: made-up models"
    served = serving_cfg(cfg)
    served["serving"]["notice"] = f"  {notice}\n"
    with TestClient(create_app(served)) as client:
        assert client.get("/health").json()["notice"] == notice
        assert client.get("/models").json()["notice"] == notice
        r = client.post("/predict/clinical", json={"features": GOOD, "figure": False})
        assert r.status_code == 200
        assert r.json()["notice"] == notice and r.json()["disclaimer"] == DISCLAIMER


@pytest.mark.parametrize("notice", ["", "   ", 3, ["a"]])
def test_a_bad_serving_notice_is_refused(notice):
    with pytest.raises(ValueError, match=r"serving\.notice"):
        serving_notice({"serving": {"notice": notice}})
    assert serving_notice({"serving": {"notice": None}}) is None
    assert serving_notice({}) is None


def test_missing_calibration_plot_is_404(tmp_path):
    cfg, results = train_tabular_stages(tmp_path, make_clinical_df())
    (results["clinical"].run_dir / "figures" / "calibration_test.png").unlink()
    with TestClient(create_app(serving_cfg(cfg))) as client:
        r = client.get("/models/clinical/calibration")
        assert r.status_code == 404 and r.json()["disclaimer"] == DISCLAIMER


# --- PLCOm2012 next to the clinical model (schema fields, fake coefficients) ----------


@pytest.fixture(scope="module")
def plco_api(tmp_path_factory):
    root = tmp_path_factory.mktemp("plco")
    cohort = make_schema_cohort(500)
    cfg = stage1_cfg(root, cohort, models={"logistic_regression": {"params": {}}})
    cfg["data"]["clinical_path"] = str(root / "cohort.csv")
    cohort.to_csv(root / "cohort.csv", index=False)
    train_clinical(cfg)
    serving = {"clinical_run": "latest", "ct_run": None, "ctnodule_run": None}
    serving |= {"fusion_run": None, "background_size": 50}
    with TestClient(create_app({**cfg, "serving": serving})) as client:
        yield client, cfg, cohort


def schema_request(person: pd.Series, client) -> dict:
    info = client.get("/models").json()["models"]["clinical"]
    names = [f["name"] for f in info["inputs"] + info["reference_inputs"]]
    return request_features(person, names)


def test_plcom2012_inputs_the_model_does_not_take_are_listed(plco_api):
    client, _, _ = plco_api
    info = client.get("/models").json()["models"]["clinical"]
    extra = {f["name"] for f in info["reference_inputs"]}
    assert extra == {"personal_cancer_history", "family_history_lung_cancer"}
    assert info["reference_model"]["available"] is True
    assert info["reference_model"]["horizon_years"] == HORIZON_YEARS


def test_plcom2012_risk_is_the_reference_models(plco_api):
    client, cfg, cohort = plco_api
    plco = PLCOm2012.load(cfg["plcom2012"]["config"])
    smokers = cohort[cohort["smoking_status"] != "never"].head(5)
    expected = plco.probability(smokers)
    for (_, person), p in zip(smokers.iterrows(), expected, strict=True):
        out = client.post("/predict/clinical", json={"features": schema_request(person, client)})
        assert out.status_code == 200, out.text
        assert out.json()["plcom2012"]["probability"] == pytest.approx(p)
        assert out.json()["plcom2012"]["note"] is None
        assert 0 < out.json()["probability"] < 1


def test_plcom2012_is_null_with_a_note_when_it_does_not_apply(plco_api):
    client, _, cohort = plco_api
    never = schema_request(cohort[cohort["smoking_status"] == "former"].iloc[0], client)
    never |= {"smoking_status": "never", "cigarettes_per_day": None}
    never |= {"smoking_duration": None, "years_since_quitting": None}
    out = client.post("/predict/clinical", json={"features": never})
    assert out.status_code == 200, out.text
    assert out.json()["plcom2012"]["probability"] is None
    assert "ever-smokers only" in out.json()["plcom2012"]["note"]

    smoker = schema_request(cohort[cohort["smoking_status"] == "former"].iloc[0], client)
    del smoker["family_history_lung_cancer"]  # optional for the model: not sent
    out = client.post("/predict/clinical", json={"features": smoker})
    assert out.status_code == 200 and out.json()["plcom2012"]["probability"] is None
    assert "family_history_lung_cancer" in out.json()["plcom2012"]["note"]

    bad = {**smoker, "personal_cancer_history": 2}  # not 0/1
    out = client.post("/predict/clinical", json={"features": bad})
    assert out.status_code == 422 and "PLCOm2012 inputs" in out.json()["detail"]


def test_unset_plcom2012_coefficients_are_never_filled_in(plco_api, tmp_path):
    client, cfg, cohort = plco_api
    plco_file = tmp_path / "plcom2012.yaml"
    raw = yaml.safe_load(Path(cfg["plcom2012"]["config"]).read_text(encoding="utf-8"))
    plco_file.write_text(yaml.safe_dump({**raw, "intercept": None}))
    run_dir = client.app.state.models.get("clinical").run.run_dir
    saved = yaml.safe_load((run_dir / "config.yaml").read_text())
    try:
        (run_dir / "config.yaml").write_text(
            yaml.safe_dump({**saved, "plcom2012": {"config": str(plco_file)}})
        )
        serving = {"clinical_run": "latest", "ct_run": None, "ctnodule_run": None}
        with TestClient(create_app({**cfg, "serving": {**serving, "fusion_run": None}})) as c2:
            info = c2.get("/models").json()["models"]["clinical"]
            assert info["reference_model"]["available"] is False
            assert info["reference_inputs"] == []
            person = cohort[cohort["smoking_status"] == "current"].iloc[0]
            names = [f["name"] for f in info["inputs"]]
            out = c2.post("/predict/clinical", json={"features": request_features(person, names)})
            assert out.status_code == 200
            assert out.json()["plcom2012"]["probability"] is None
            assert "not set yet" in out.json()["plcom2012"]["note"]
    finally:
        (run_dir / "config.yaml").write_text(yaml.safe_dump(saved))


# --- /api (dashboard) on the trained runs ----------------------------------------------


def test_a_dashboard_assessment_is_the_served_clinical_models(api):
    client, info = api
    preds = saved(info, "clinical")
    table = info["clinical_df"].set_index("patient_id")
    pid = preds.query("split == 'test'").index[0]
    body = {"patient": {"code": "TEST-1"}, "features": request_features(table.loc[pid], FEATURES)}
    r = client.post("/api/predict/clinical", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["assessment"]["clinical_risk"] == pytest.approx(preds.loc[pid, "prob"])
    shaps = [abs(f["shap"]) for f in out["top_shap"]]
    assert shaps == sorted(shaps, reverse=True)  # largest first
    assert {f["feature"] for f in out["top_shap"]} == set(FEATURES)  # all 3 (fewer than 8)
    assert out["assessment"]["risk_band"] is None and "not set" in out["risk_band_note"]
    assert out["plco_note"] and out["assessment"]["plco_risk"] is None
    assert out["runs"] == {"clinical": info["clinical"].run_dir.name}


def test_a_whole_scan_ct_job_and_the_fused_risk_reproduce_the_saved_predictions(api):
    client, info = api
    preds = {s: saved(info, s) for s in ("clinical", "ct", "fusion")}
    table = info["clinical_df"].set_index("patient_id")
    pid = preds["fusion"].query("split == 'test'").index[0]
    with open(info["scans"][pid], "rb") as f:
        r = client.post(
            "/api/ct/upload", files={"files": ("scan.nii.gz", f)}, data={"patient_code": "FUSE-1"}
        )
    assert r.status_code == 202, r.text
    job = client.get(r.json()["status_url"]).json()
    assert job["status"] == "done" and job["stage"] == "ct" and job["nodules"] == []
    assert job["patient_ct_score"] == pytest.approx(
        preds["ct"].loc[pid, "prob"], abs=PROB_TOLERANCE
    )
    body = {
        "patient": {"code": "FUSE-1"},
        "features": request_features(table.loc[pid], FEATURES),
        "ct_job_id": job["job_id"],
    }
    out = client.post("/api/predict/clinical", json=body).json()
    a = out["assessment"]
    assert a["fused_risk"] == pytest.approx(preds["fusion"].loc[pid, "prob"], abs=PROB_TOLERANCE)
    assert a["risk"] == a["fused_risk"] and out["warnings"] == []
    assert set(out["runs"]) == {"clinical", "ct", "fusion"}


def test_dashboard_metrics_are_the_served_runs_saved_test_metrics(api):
    client, info = api
    stages = {s["stage"]: s for s in client.get("/api/model/metrics").json()["stages"]}
    for stage in ("clinical", "ct", "fusion"):
        saved_metrics = json.loads((info[stage].run_dir / "metrics.json").read_text())["test"]
        assert stages[stage]["available"] and stages[stage]["run"] == info[stage].run_dir.name
        assert stages[stage]["auc"] == pytest.approx(saved_metrics["auc"])
        assert stages[stage]["brier"] == pytest.approx(saved_metrics["brier"])
        assert stages[stage]["n"] == saved_metrics["n"]
        assert stages[stage]["roc"][-1] == {"fpr": 1.0, "tpr": 1.0}
        assert sum(p["count"] for p in stages[stage]["calibration"]) == saved_metrics["n"]
    assert stages["ctnodule"]["available"] is False
    assert "fusion_minus_ct" in stages["fusion"]["auc_difference"]
