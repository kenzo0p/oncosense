"""The REST API end to end, on trained synthetic runs of all three stages (no real data)."""

import logging
import math

import pytest
import yaml
from conftest import make_clinical_df, request_features, train_tabular_stages
from fastapi.testclient import TestClient

from api.main import CONFIG_ENV, create_app
from lungrisk.clinical.train import train_clinical
from lungrisk.common.predictions import load_predictions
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
    for stage in ("clinical", "ct", "fusion"):
        assert body["models"][stage] == {
            "available": True,
            "run": info[stage].run_dir.name,
            "reason": None,
        }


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
            ct = client.post("/predict/ct", files={"file": ("scan.nii.gz", f)}).json()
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


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ({"features": {**GOOD, "num_signal": True}}, "valid"),
        ({"features": {**GOOD, "cat_a": ["x"]}}, "valid"),
        ({"features": GOOD, "extra": 1}, "Extra inputs"),
        ({"features": [0.5, 0.1, "x"]}, "valid dictionary"),
        ({"features": {"num_signal": 0.5}}, "Missing feature"),
        ({"features": {**GOOD, "age": 50}}, "Unknown feature"),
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
    r = client.post("/predict/ct", files={"file": (filename, data)})
    assert r.status_code == status and match in r.json()["detail"]
    assert r.json()["disclaimer"] == DISCLAIMER


def test_ct_upload_needs_a_file(api):
    client, _ = api
    assert client.post("/predict/ct").status_code == 422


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
            client.post("/predict/ct", files={"file": ("Jane Doe 1970.nii.gz", f)})
        client.post("/predict/ct", files={"file": ("Jane Doe 1970.nii.gz", b"junk")})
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
        assert client.post("/predict/ct", files={"file": ("a.nii", b"x")}).status_code == 503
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


def test_missing_calibration_plot_is_404(tmp_path):
    cfg, results = train_tabular_stages(tmp_path, make_clinical_df())
    (results["clinical"].run_dir / "figures" / "calibration_test.png").unlink()
    with TestClient(create_app(serving_cfg(cfg))) as client:
        r = client.get("/models/clinical/calibration")
        assert r.status_code == 404 and r.json()["disclaimer"] == DISCLAIMER
