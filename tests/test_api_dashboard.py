"""The dashboard API (``/api``) with tiny stand-in models: no weights, no worker, no data/.

The stand-ins (``Fake*``) have the methods the API calls on the served models; their
numbers are arbitrary and mean nothing. The real models behind the same endpoints are
tested in test_api.py (clinical, whole-scan CT, fusion) and test_serving_nodules.py.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import zipfile
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from PIL import Image
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score
from sqlmodel import Session, select

from api.dashboard import (
    NOT_STORED,
    TOP_SHAP,
    patient_details_from_features,
    runs_of,
    setup_dashboard,
    weekly_counts,
)
from api.db import Assessment, CTJob, Patient, add_missing_columns, make_engine
from api.main import create_app
from api.schemas import CODE_RULE, PatientRef
from api.settings import Settings
from lungrisk.common.config import ConfigError
from lungrisk.explain.wording import HIGHER, LOWER, forbidden_words
from lungrisk.serving.common import DISCLAIMER, Prediction
from lungrisk.serving.ct_service import PATIENT_SCORE, WorkerError
from lungrisk.serving.registry import ServedModels, StageStatus

PNG = b"\x89PNG\r\n\x1a\n"
PATCH_SHAPE = (6, 8, 10)  # z, y, x: not a cube, so each plane's size is checked
BANDS = {"low_below": 0.2, "high_from": 0.6, "source": "TEST ONLY: arbitrary cut-offs"}
NUMERIC = [f"m{i}" for i in range(1, 10)]  # nine markers + age + sex: more than TOP_SHAP
RUNS = {
    "clinical": "20261201-000000_clinical_fake",
    "ctnodule": "20261201-000001_nodules_fake",
    "ct": "20261201-000002_ct_fake",
    "fusion": "20261201-000003_fusion_fake",
}


# --- stand-in models (arbitrary arithmetic, no medical meaning) -------------------------


@dataclass
class FakeRun:
    name: str
    run_dir: Path
    config: dict[str, Any]
    predictions: pd.DataFrame


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


class FakeModel:
    stage = ""
    verified = True

    def __init__(self, run: FakeRun) -> None:
        self.run = run

    def info(self) -> dict[str, Any]:
        return {"stage": self.stage, "run": self.run.name, "verified": self.verified}


class FakeClinical(FakeModel):
    stage = "clinical"

    def contributions(self, features: dict[str, Any]) -> dict[str, float]:
        out = {m: 0.1 * i * float(features.get(m) or 0.0) for i, m in enumerate(NUMERIC, 1)}
        age = features.get("age")
        out["age"] = 0.0 if age is None else 0.01 * (float(age) - 60)
        out["sex"] = {"male": 0.2, "female": -0.2}.get(features.get("sex"), 0.0)
        return out

    def predict(self, features, *, explain=True, top_k=5, figure=False) -> Prediction:
        unknown = sorted(set(features) - {*NUMERIC, "age", "sex"})
        if unknown:
            raise ValueError(f"Unknown feature(s) {unknown}")
        if "m1" not in features:
            raise ValueError("Missing feature 'm1'")
        contributions = self.contributions(features)
        ranked = sorted(contributions.items(), key=lambda kv: (-abs(kv[1]), kv[0]))[:top_k]
        factors = [
            {
                "feature": k,
                "value": str(features.get(k)),
                "shap": v,
                "direction": "higher" if v > 0 else "lower" if v < 0 else "none",
                "text": f"{k} = {features.get(k)}: {HIGHER if v > 0 else LOWER}",
            }
            for k, v in ranked
        ]
        plco = {
            "model": "PLCOm2012",
            "probability": 0.0123 if features.get("m9") else None,
            "horizon_years": 6,
            "note": None if features.get("m9") else "Not computed (fake)",
            "source": "fake source",
        }
        pred = Prediction(probability=sigmoid(-1 + sum(contributions.values())))
        pred.details = {"plcom2012": plco}
        if explain:
            pred.base_value, pred.contributions = -1.0, contributions
            pred.details |= {"top_factors": factors, "interpretation": "fake interpretation"}
        return pred


def fake_arrays(centre: list[float]) -> tuple[np.ndarray, np.ndarray]:
    patch = np.linspace(0, 1, math.prod(PATCH_SHAPE)).reshape(PATCH_SHAPE)
    zz, yy, xx = np.indices(PATCH_SHAPE)
    cam = np.exp(-((zz - 3) ** 2 + (yy - 4) ** 2 + (xx - 5) ** 2) / 4.0)
    return patch.astype(np.float16), (cam / cam.max()).astype(np.float16)


class FakeNodule(FakeModel):
    stage = "ctnodule"
    max_nodules = 3
    max_upload_bytes = 1 << 16
    timeout_s = 5
    target_layer = "layer2"

    def __init__(self, run: FakeRun) -> None:
        self.run = run
        self.patch_settings = {"spacing_mm": 1.25}
        self.scan_paths: list[Path] = []
        self.probe = None  # called during analysis (tests read the job then)

    def analyse_path(self, path, centres, *, on_progress=None):
        self.scan_paths.append(Path(path))
        assert Path(path).exists()  # the saved upload exists while the job runs
        if any(c[0] > 1000 for c in centres):
            raise WorkerError("scan", "Nodule 1 is outside the scan (world mm: fake)")
        nodules = []
        for i, c in enumerate(centres):
            patch, cam = fake_arrays(c)
            nodules.append({"probability": sigmoid(c[0] / 10), "patch": patch, "cam": cam})
            if on_progress is not None:
                on_progress((i + 1) / len(centres))
            if self.probe is not None:
                self.probe()
        return {
            "nodules": nodules,
            "probability": max(n["probability"] for n in nodules),
            "patient_score": PATIENT_SCORE,
            "feature_map_grid": [2, 2, 2],
        }


class FakeScan(FakeModel):
    stage = "ct"
    max_upload_bytes = 1 << 16
    timeout_s = 5

    def analyse_path(self, path, *, on_progress=None):
        if on_progress is not None:
            on_progress(1.0)
        return {"probability": 0.3}


class FakeFusion(FakeModel):
    stage = "fusion"

    def __init__(self, run: FakeRun, inputs: dict[str, str]) -> None:
        self.run, self.input_runs = run, inputs
        self.input_paths = {s: Path(f"{r}_{s}.csv") for s, r in inputs.items()}

    def predict(self, probabilities, *, explain=True) -> Prediction:
        if set(probabilities) != set(self.input_runs):
            raise ValueError("Send one probability per input")
        return Prediction(probability=sum(probabilities.values()) / len(probabilities))


# --- fixtures ------------------------------------------------------------------------


def write_run(root: Path, name: str, entry: str, *, n: int = 60, seed: int = 0) -> FakeRun:
    """A run folder with a metrics.json entry and test predictions (synthetic)."""
    rng = np.random.default_rng(seed)
    y = np.tile([0, 1, 0], n // 3)
    prob = np.clip(0.25 + 0.4 * y + rng.normal(0, 0.15, len(y)), 0.01, 0.99)
    preds = pd.DataFrame(
        {
            "patient_id": [f"P{i}" for i in range(len(y))],
            "split": ["test"] * (len(y) // 2) + ["oof"] * (len(y) - len(y) // 2),
            "label": y,
            "prob": prob,
        }
    )
    test = preds[preds["split"] == "test"]
    run_dir = root / "reports" / "runs" / name
    (run_dir / "figures").mkdir(parents=True, exist_ok=True)
    saved = {
        entry: {
            "auc": roc_auc_score(test["label"], test["prob"]),
            "auc_ci_low": 0.6,
            "auc_ci_high": 0.95,
            "ci_level": 0.95,
            "n_bootstrap": 100,
            "brier": float(np.mean((test["prob"] - test["label"]) ** 2)),
            "n": len(test),
            "n_positive": int(test["label"].sum()),
        },
        "auc_difference": {"test": {"fusion_minus_clinical": {"delta": 0.05, "ci_low": 0.01}}},
    }
    (run_dir / "metrics.json").write_text(json.dumps(saved))
    cfg = {"data": {"label_col": "label"}, "evaluation": {"calibration_bins": 5}}
    return FakeRun(name, run_dir, cfg, preds)


def served(root: Path, *, fusion_inputs: dict[str, str] | None = None) -> ServedModels:
    clinical = FakeClinical(write_run(root, RUNS["clinical"], "test", seed=1))
    nodule = FakeNodule(write_run(root, RUNS["ctnodule"], "test_patient", seed=2))
    fusion_run = write_run(root, RUNS["fusion"], "test", seed=3)
    inputs = fusion_inputs or {"clinical": RUNS["clinical"], "ctnodule": RUNS["ctnodule"]}
    models = {"clinical": clinical, "ctnodule": nodule, "fusion": FakeFusion(fusion_run, inputs)}
    status = {s: StageStatus(True, run=m.run.name) for s, m in models.items()}
    status["ct"] = StageStatus(False, reason="serving.ct_run is null")
    return ServedModels(models=models, status=status)


def app_cfg(root: Path, **serving: Any) -> dict[str, Any]:
    return {
        "seed": 7,
        "paths": {
            "reports_dir": str(root / "reports"),
            "explanations_dir": str(root / "explanations"),
            "api_dir": str(root / "api"),
        },
        "serving": {"risk_bands": BANDS, **serving},
    }


def settings(**kwargs: Any) -> Settings:
    return Settings(_env_file=None, **kwargs)


def make_client(root: Path, models: ServedModels | None = None, **serving: Any) -> TestClient:
    models = models if models is not None else served(root)
    return TestClient(
        create_app(app_cfg(root, **serving), settings=settings(), load=lambda c: models)
    )


@pytest.fixture
def api(tmp_path):
    with make_client(tmp_path, notice="TEST NOTICE") as client:
        yield client


def features(**values: Any) -> dict[str, Any]:
    out = {m: 0.5 for m in NUMERIC}
    return out | {"age": 64, "sex": "male"} | values


def assess(client, code="PT-001", ct_job_id=None, **values):
    body = {"patient": {"code": code}, "features": features(**values)}
    if ct_job_id is not None:
        body["ct_job_id"] = ct_job_id
    return client.post("/api/predict/clinical", json=body)


MHD = b"ObjectType = Image\nNDims = 3\nDimSize = 2 2 2\nElementType = MET_SHORT\n"
MHD += b"ElementDataFile = whatever.raw\n"


def mhd_raw(header=MHD, data=b"\x00" * 16):
    return [("files", ("Jane Doe.mhd", header)), ("files", ("Jane Doe.raw", data))]


CANDIDATES = [
    {"x": 10.0, "y": -20.0, "z": 30.0, "diameter_mm": 6.5},
    {"x": -5.0, "y": 0.0, "z": 12.5},
]


def upload(client, files=None, nodules=CANDIDATES, **fields):
    data = {"patient_code": "PT-001", **fields}
    if nodules is not None:
        data["nodules"] = json.dumps(nodules)
    return client.post("/api/ct/upload", files=files or mhd_raw(), data=data)


# --- service -------------------------------------------------------------------------


def test_openapi_describes_every_answer_and_error(api):
    spec = api.get("/openapi.json").json()
    schemas = spec["components"]["schemas"]
    assert {"ErrorResponse", "ClinicalAssessmentResponse", "CTJobResponse"} <= set(schemas)
    for path, item in spec["paths"].items():
        for method, op in item.items():
            ok = op["responses"].get("200") or op["responses"].get("202")
            content = ok["content"]
            if path != "/models/{stage}/calibration":
                ref = content["application/json"]["schema"].get("$ref", "")
                assert ref.startswith("#/components/schemas/"), (method, path)
            if path.startswith("/api/") and op.get("parameters", op.get("requestBody")):
                err = op["responses"]["422"]["content"]["application/json"]["schema"]
                assert err["$ref"].endswith("/ErrorResponse"), (method, path)


def test_cors_lets_the_dashboard_origin_call_the_api(api):
    pre = {"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"}
    r = api.options("/api/predict/clinical", headers=pre)
    assert r.headers["access-control-allow-origin"] == "http://localhost:3000"
    r = api.get("/api/stats", headers={"Origin": "http://localhost:3000"})
    assert r.headers["access-control-allow-origin"] == "http://localhost:3000"
    r = api.get("/api/stats", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in r.headers
    r = api.get("/api/patients/999", headers={"Origin": "http://localhost:3000"})
    assert r.status_code == 404  # errors carry the header too
    assert r.headers["access-control-allow-origin"] == "http://localhost:3000"


def test_every_answer_has_the_disclaimer_and_the_notice(api):
    job = upload(api).json()
    assess(api)
    for path in (
        "/health",
        "/models",
        "/api/patients",
        "/api/patients/1",
        "/api/assessments",
        "/api/stats",
        "/api/model/metrics",
        f"/api/ct/jobs/{job['job_id']}",
        f"/api/ct/jobs/{job['job_id']}/slices?nodule=1",
    ):
        body = api.get(path).json()
        assert body["disclaimer"] == DISCLAIMER and body["notice"] == "TEST NOTICE", path
    assert assess(api).json()["notice"] == "TEST NOTICE"
    assert "not for clinical use" in api.get("/api/patients/99").json()["disclaimer"]


def test_errors_have_detail_and_code(api):
    r = api.get("/api/patients/99")
    assert r.status_code == 404
    assert r.json() == {
        "detail": "No patient with id 99",
        "code": "patient_not_found",
        "disclaimer": DISCLAIMER,
    }
    r = api.get("/api/nothing")
    assert r.status_code == 404 and r.json()["code"] == "not_found"
    r = api.post("/api/predict/clinical", json={"patient": {"code": "A"}, "features": [1]})
    body = r.json()
    assert r.status_code == 422 and body["code"] == "validation_error"
    assert body["errors"] == ["features: Input should be a valid dictionary"]
    assert body["detail"] == "features: Input should be a valid dictionary"
    r = assess(api, m1=None, other=1)
    assert r.status_code == 422 and r.json()["code"] == "invalid_input"
    assert "Unknown feature" in r.json()["detail"]


# --- assessments ---------------------------------------------------------------------


def test_a_clinical_assessment_is_saved_with_its_band_and_top_8_shap_values(api):
    r = assess(api, code="PT-001", m9=2.0)
    assert r.status_code == 200, r.text
    body = r.json()
    a = body["assessment"]
    fake = FakeClinical(None)
    expected = sigmoid(-1 + sum(fake.contributions(features(m9=2.0)).values()))
    assert a["clinical_risk"] == pytest.approx(expected)
    assert a["risk"] == a["clinical_risk"] and body["risk_basis"] == "clinical_risk"
    assert a["risk_band"] == "high" and body["risk_band_note"] is None  # >= 0.6 (test bands)
    assert a["plco_risk"] == pytest.approx(0.0123) and body["plco_note"] is None
    assert a["ct_score"] is None and a["fused_risk"] is None
    assert a["model_version"] == f"clinical={RUNS['clinical']}"
    assert a["inputs"] == {"features": features(m9=2.0), "ct_job_id": None}
    assert len(body["top_shap"]) == TOP_SHAP == 8
    shaps = [abs(f["shap"]) for f in body["top_shap"]]
    assert shaps == sorted(shaps, reverse=True)
    assert body["top_shap"][0] == {
        "feature": "m9",
        "value": "2.0",
        "shap": pytest.approx(0.9 * 2.0),
        "direction": "higher",
        "text": f"m9 = 2.0: {HIGHER}",
    }
    assert not any(forbidden_words(f["text"]) for f in body["top_shap"])
    assert body["runs"] == {"clinical": RUNS["clinical"]}
    assert datetime.fromisoformat(a["created_at"]).tzinfo is not None

    stored = api.get(f"/api/patients/{a['patient_id']}").json()
    assert stored["assessments"] == [a]


def test_an_assessment_reads_back_as_it_was_answered(api):
    made = assess(api, code="PT-READ", m9=2.0).json()
    assert made["risk_band_cutoffs"] == BANDS  # the cut-offs its band was given with
    read = api.get(f"/api/assessments/{made['assessment']['id']}")
    assert read.status_code == 200, read.text
    assert read.json() == made
    assert len(read.json()["top_shap"]) == TOP_SHAP


def test_an_unknown_assessment_is_404_and_ids_are_checked(api):
    r = api.get("/api/assessments/99")
    assert r.status_code == 404 and r.json()["code"] == "assessment_not_found"
    assert api.get("/api/assessments/0").status_code == 422
    assert api.get("/api/assessments/abc").status_code == 422


def test_an_assessment_saved_without_details_reads_back_with_notes(api):
    a = assess(api, code="PT-OLD").json()["assessment"]
    with Session(api.app.state.dashboard.engine) as session:
        row = session.get(Assessment, a["id"])
        row.details = None  # as saved before details were stored
        session.add(row)
        session.commit()
    body = api.get(f"/api/assessments/{a['id']}").json()
    assert body["assessment"] == a
    assert body["risk_basis"] == "clinical_risk" and body["runs"] == {"clinical": RUNS["clinical"]}
    assert body["top_shap"] == [] and body["shap_note"] == NOT_STORED
    assert body["risk_band_cutoffs"] is None and body["warnings"] == []
    assert body["plco_horizon_years"] == 6 and body["plco_source"]


def test_runs_come_back_from_the_model_version():
    assert runs_of("clinical=a_1; ctnodule=b=2; fusion=c") == {
        "clinical": "a_1",
        "ctnodule": "b=2",
        "fusion": "c",
    }
    assert runs_of("") == {}


def test_an_older_database_gets_the_new_columns(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path / 'old.db'}")
    with Session(engine) as session:
        session.add(Patient(code="P1"))
        session.flush()
        session.add(Assessment(patient_id=1, inputs={}, clinical_risk=0.1, model_version="m"))
        session.commit()
    with engine.begin() as connection:  # the table as it was before the column existed
        connection.execute(sa.text("ALTER TABLE assessment DROP COLUMN details"))
    assert add_missing_columns(engine) == ["assessment.details"]
    assert add_missing_columns(engine) == []
    with Session(engine) as session:
        row = session.exec(select(Assessment)).one()
        assert row.details is None and row.clinical_risk == pytest.approx(0.1)


def test_risk_bands_follow_the_configured_cut_offs(api):
    low = assess(api, **dict.fromkeys(NUMERIC, -1.0)).json()["assessment"]
    mid = assess(api, **dict.fromkeys(NUMERIC, 0.05), age=60, sex=None).json()["assessment"]
    assert low["risk"] < 0.2 and low["risk_band"] == "low"
    assert 0.2 <= mid["risk"] < 0.6 and mid["risk_band"] == "intermediate"


def test_without_risk_bands_the_band_is_null_with_a_note(tmp_path):
    cfg = app_cfg(tmp_path)
    cfg["serving"]["risk_bands"] = {"low_below": None, "high_from": None, "source": None}
    models = served(tmp_path)
    with TestClient(create_app(cfg, settings=settings(), load=lambda c: models)) as client:
        body = assess(client).json()
        assert body["assessment"]["risk_band"] is None and body["risk_band_cutoffs"] is None
        assert "not set" in body["risk_band_note"]
        read = client.get(f"/api/assessments/{body['assessment']['id']}").json()
        assert read == body
        stats = client.get("/api/stats").json()
        assert stats["risk_band_counts"]["unbanded"] == 1
        assert stats["risk_band_cutoffs"] is None and "not set" in stats["risk_band_note"]


def test_a_half_set_risk_band_config_stops_the_api(tmp_path):
    cfg = app_cfg(tmp_path)
    cfg["serving"]["risk_bands"] = {"low_below": 0.1, "high_from": None, "source": "x"}
    app = create_app(cfg, settings=settings(), load=lambda c: served(tmp_path))
    with pytest.raises(ConfigError, match="both"), TestClient(app):
        pass


def test_patients_are_found_by_code_and_get_age_and_sex(api):
    first = assess(api, code="PT-9", age=71, sex="female").json()["assessment"]
    again = assess(api, code="PT-9", age=72, sex="female").json()["assessment"]
    assert first["patient_id"] == again["patient_id"]
    patient = api.get(f"/api/patients/{first['patient_id']}").json()["patient"]
    assert patient | {"created_at": None} == {
        "id": first["patient_id"],
        "code": "PT-9",
        "age": 72,
        "sex": "female",
        "created_at": None,
    }
    by_id = {"patient": {"id": first["patient_id"], "age": 73}, "features": features(age=None)}
    r = api.post("/api/predict/clinical", json=by_id)
    assert r.status_code == 200 and r.json()["assessment"]["patient_code"] == "PT-9"
    assert api.get(f"/api/patients/{first['patient_id']}").json()["patient"]["age"] == 73


@pytest.mark.parametrize(
    ("patient", "error"),
    [
        ({"code": "Jane Doe"}, f"patient.code: {CODE_RULE}"),
        ({"code": ""}, f"patient.code: {CODE_RULE}"),
        ({"code": "x" * 33}, f"patient.code: {CODE_RULE}"),
        ({}, "patient: Give the patient's id or code (one of them)"),
        ({"id": 1, "code": "A1"}, "patient: Give the patient's id or code (one of them)"),
        ({"code": "A1", "age": 200}, "patient.age: Input should be less than or equal to 130"),
        ({"code": "A1", "sex": "M"}, "patient.sex: Input should be 'female' or 'male'"),
        ({"code": "A1", "name": "x"}, "patient.name: Extra inputs are not permitted"),
    ],
)
def test_patient_references_are_checked(api, patient, error):
    r = api.post("/api/predict/clinical", json={"patient": patient, "features": features()})
    assert r.status_code == 422 and r.json()["errors"] == [error]


def test_unknown_patient_id_is_404_and_nothing_is_saved(api):
    r = api.post("/api/predict/clinical", json={"patient": {"id": 5}, "features": features()})
    assert r.status_code == 404 and r.json()["code"] == "patient_not_found"
    assert api.get("/api/assessments").json()["total"] == 0


def test_non_finite_values_are_refused(api):
    raw = json.dumps({"patient": {"code": "A1"}, "features": {**features(), "m1": float("nan")}})
    r = api.post("/api/predict/clinical", content=raw, headers={"content-type": "application/json"})
    assert r.status_code == 422 and "finite" in r.json()["detail"]


def test_patient_details_come_from_the_inputs_without_changing_them():
    ref = PatientRef(code="A1")
    given = {"age": 64.0, "sex": " Female ", "m1": 1}
    snapshot = dict(given)
    out = patient_details_from_features(ref, given)
    assert (out.age, out.sex) == (64, "female")
    assert given == snapshot and ref.age is None and ref.sex is None  # inputs not modified
    kept = patient_details_from_features(PatientRef(code="A1", age=50, sex="male"), given)
    assert (kept.age, kept.sex) == (50, "male")  # values given with the patient win
    for bad in (
        {"age": float("nan")},
        {"age": True},
        {"age": 64.5},
        {"age": -1},
        {"age": "64"},
        {"sex": "x"},
        {"sex": 1},
        {},
    ):
        out = patient_details_from_features(ref, bad)
        assert (out.age, out.sex) == (None, None), bad


# --- CT jobs -------------------------------------------------------------------------


def test_a_ct_upload_is_scored_in_the_background(api):
    r = upload(api)
    assert r.status_code == 202, r.text
    created = r.json()
    assert created["status"] == "queued" and created["progress"] == 0
    assert created["stage"] == "ctnodule"  # known before scoring (the dashboard's steps)
    assert created["nodules"] is None and created["patient_ct_score"] is None
    assert created["status_url"] == f"/api/ct/jobs/{created['job_id']}"
    assert len(created["job_id"]) == 32

    job = api.get(created["status_url"]).json()  # the background task has run by now
    assert job["status"] == "done" and job["progress"] == 1 and job["error"] is None
    assert job["stage"] == "ctnodule" and job["run"] == RUNS["ctnodule"]
    probs = [sigmoid(10.0 / 10), sigmoid(-5.0 / 10)]
    assert job["nodules"] == [
        {
            "id": 1,
            "x": 10.0,
            "y": -20.0,
            "z": 30.0,
            "diameter_mm": 6.5,
            "malignancy_prob": probs[0],
        },
        {"id": 2, "x": -5.0, "y": 0.0, "z": 12.5, "diameter_mm": None, "malignancy_prob": probs[1]},
    ]
    assert job["patient_ct_score"] == pytest.approx(max(probs))
    assert job["patient_score_rule"] == PATIENT_SCORE and job["slices_available"] is True
    nodule_model = api.app.state.models.get("ctnodule")
    assert not nodule_model.scan_paths[-1].exists()  # the uploaded scan is deleted


def test_job_progress_moves_forward_while_it_runs(api):
    seen = []

    def probe():
        with Session(api.app.state.dashboard.engine) as session:
            job = session.exec(select(CTJob)).one()
            seen.append((job.status, job.progress))

    api.app.state.models.get("ctnodule").probe = probe
    upload(api, nodules=[*CANDIDATES, {"x": 1.0, "y": 2.0, "z": 3.0}])
    assert [s for s, _ in seen] == ["running"] * 3
    progress = [p for _, p in seen]
    assert progress == sorted(progress) and 0.05 < progress[0] < progress[-1] < 1


def test_a_job_the_model_cannot_score_is_failed_with_the_reason(api):
    job = upload(api, nodules=[{"x": 5000.0, "y": 0.0, "z": 0.0}]).json()
    job = api.get(job["status_url"]).json()
    assert job["status"] == "failed" and job["nodules"] is None
    assert job["error"] == "Nodule 1 is outside the scan (world mm: fake)"
    r = api.get(f"{job['status_url']}/slices?nodule=1")
    assert r.status_code == 409 and r.json()["code"] == "ct_job_not_done"


def test_without_nodules_the_whole_scan_model_is_used(tmp_path):
    models = served(tmp_path)
    r = None
    with make_client(tmp_path, models) as client:
        r = upload(client, nodules=None)
        assert r.status_code == 503 and "serving.ct_run is null" in r.json()["detail"]
        assert r.json()["code"] == "model_unavailable"
    models.models["ct"] = FakeScan(write_run(tmp_path / "ct", RUNS["ct"], "test"))
    with make_client(tmp_path, models) as client:
        job = client.get(upload(client, nodules=None).json()["status_url"]).json()
        assert job["status"] == "done" and job["stage"] == "ct" and job["nodules"] == []
        assert job["patient_ct_score"] == 0.3 and job["slices_available"] is False
        r = client.get(f"{job['status_url']}/slices?nodule=1")
        assert r.status_code == 404 and r.json()["code"] == "no_slices"


def test_a_dicom_zip_is_accepted(api):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("study/1.dcm", b"x" * 10)
    r = upload(api, files=[("files", ("Jane Doe.zip", buf.getvalue()))])
    assert r.status_code == 202
    assert api.get(r.json()["status_url"]).json()["status"] == "done"


@pytest.mark.parametrize(
    ("files", "nodules", "fields", "status", "match"),
    [
        ([("files", ("scan.png", b"x"))], CANDIDATES, {}, 415, "Unsupported file type"),
        ([("files", ("scan.mhd", MHD))], CANDIDATES, {}, 422, "go together"),
        ([("files", ("scan.nii", b"0" * (1 << 17)))], CANDIDATES, {}, 413, "larger than"),
        (None, [{"x": 1, "y": 2}], {}, 422, "nodules.0.z: Field required"),
        (None, [{"x": 1, "y": 2, "z": 3, "diameter_mm": 0}], {}, 422, "greater than 0"),
        (None, [], {}, 422, "nodules: Give at least one nodule"),
        (None, [CANDIDATES[0]] * 4, {}, 422, "Give 1 to 3 nodules"),
        (None, CANDIDATES, {"patient_code": "Jane Doe"}, 422, "patient.code"),
        (None, CANDIDATES, {"patient_id": 9}, 404, "No patient"),
    ],
)
def test_ct_upload_errors(api, files, nodules, fields, status, match):
    data = ({} if "patient_id" in fields else {"patient_code": "PT-001"}) | fields
    if nodules is not None:
        data["nodules"] = json.dumps(nodules)
    r = api.post("/api/ct/upload", files=files or mhd_raw(), data=data)
    assert r.status_code == status and match in r.json()["detail"], r.text
    assert r.json()["disclaimer"] == DISCLAIMER
    assert api.get("/api/stats").json()["ct_jobs"] == {
        "queued": 0,
        "running": 0,
        "done": 0,
        "failed": 0,
    }


def test_ct_upload_needs_a_scan_and_a_patient(api):
    r = api.post("/api/ct/upload", data={"patient_code": "A1"})
    assert r.status_code == 422 and r.json()["errors"] == ["files: Field required"]
    r = api.post("/api/ct/upload", files=mhd_raw(), data={"nodules": json.dumps(CANDIDATES)})
    assert r.status_code == 422
    assert r.json()["errors"] == ["patient: Give the patient's id or code (one of them)"]


def test_job_ids_are_checked(api):
    r = api.get("/api/ct/jobs/../../etc")
    assert r.status_code == 404
    r = api.get("/api/ct/jobs/not-a-job-id")
    assert r.status_code == 422 and r.json()["code"] == "validation_error"
    r = api.get(f"/api/ct/jobs/{'0' * 32}")
    assert r.status_code == 404 and r.json()["code"] == "ct_job_not_found"


@pytest.mark.parametrize(
    ("plane", "size"), [("axial", (8, 10)), ("coronal", (6, 10)), ("sagittal", (6, 8))]
)
def test_slices_and_heatmaps_of_each_plane(api, plane, size):
    job = upload(api).json()
    r = api.get(f"{job['status_url']}/slices", params={"nodule": 2, "plane": plane, "scale": 3})
    assert r.status_code == 200, r.text
    body = r.json()
    axis = {"axial": 0, "coronal": 1, "sagittal": 2}[plane]
    assert body["n_slices"] == PATCH_SHAPE[axis] == len(body["slices"]) == len(body["heatmaps"])
    assert body["centre_index"] == PATCH_SHAPE[axis] // 2
    assert (body["height"], body["width"]) == (size[0] * 3, size[1] * 3)
    assert body["voxel_mm"] == 1.25 and body["scale"] == 3
    for i, (s, h) in enumerate(zip(body["slices"], body["heatmaps"], strict=True)):
        gray = Image.open(io.BytesIO(base64.b64decode(s)))
        heat = Image.open(io.BytesIO(base64.b64decode(h)))
        assert gray.mode == "L" and heat.mode == "RGBA"
        assert gray.size == heat.size == (body["width"], body["height"])
        if i == body["centre_index"]:  # the map's peak is in the centre slice
            assert np.asarray(heat)[..., 3].max() == 255


def test_slice_requests_are_checked(api):
    url = upload(api).json()["status_url"]
    r = api.get(f"{url}/slices", params={"nodule": 3})
    assert r.status_code == 404 and r.json()["code"] == "nodule_not_found"
    r = api.get(f"{url}/slices", params={"nodule": 1, "plane": "oblique"})
    assert r.status_code == 422
    r = api.get(f"{url}/slices", params={"nodule": 1, "scale": 9})
    assert r.status_code == 422
    r = api.get(f"{url}/slices")
    assert r.status_code == 422 and r.json()["errors"] == ["nodule: Field required"]
    for path in Path(api.app.state.dashboard.jobs_dir).rglob("*.npz"):
        path.unlink()
    r = api.get(f"{url}/slices", params={"nodule": 1})
    assert r.status_code == 404 and r.json()["code"] == "slices_not_found"


def test_patch_files_go_to_the_explanations_folder(api, tmp_path):
    job = upload(api).json()
    files = sorted((tmp_path / "explanations" / "api_ct_jobs" / job["job_id"]).iterdir())
    assert [f.name for f in files] == ["nodule_1.npz", "nodule_2.npz"]
    assert not list((tmp_path / "reports").rglob("*.npz"))


# --- assessments with a CT job ---------------------------------------------------------


def test_an_assessment_with_a_ct_job_has_the_ct_score_and_the_fused_risk(api):
    job = upload(api, patient_code="PT-001").json()
    ct = api.get(job["status_url"]).json()["patient_ct_score"]
    body = assess(api, code="PT-001", ct_job_id=job["job_id"]).json()
    a = body["assessment"]
    assert a["ct_score"] == pytest.approx(ct)
    assert a["fused_risk"] == pytest.approx((a["clinical_risk"] + ct) / 2)  # the fake fusion
    assert a["risk"] == a["fused_risk"] and body["risk_basis"] == "fused_risk"
    assert body["runs"] == {
        "clinical": RUNS["clinical"],
        "ctnodule": RUNS["ctnodule"],
        "fusion": RUNS["fusion"],
    }
    assert a["model_version"] == "; ".join(f"{k}={v}" for k, v in body["runs"].items())
    assert a["inputs"]["ct_job_id"] == job["job_id"] and body["warnings"] == []


def test_a_ct_job_must_be_done_and_the_same_patients(api):
    job = upload(api, patient_code="PT-001").json()
    r = assess(api, code="PT-002", ct_job_id=job["job_id"])
    assert r.status_code == 409 and r.json()["code"] == "ct_job_other_patient"
    assert api.get("/api/patients").json()["total"] == 1  # PT-002 was not created
    r = assess(api, ct_job_id="f" * 32)
    assert r.status_code == 404 and r.json()["code"] == "ct_job_not_found"
    with Session(api.app.state.dashboard.engine) as session:
        session.add(CTJob(id="a" * 32, patient_id=1, status="running"))
        session.commit()
    r = assess(api, ct_job_id="a" * 32)
    assert r.status_code == 409 and r.json()["code"] == "ct_job_not_done"
    r = assess(api, ct_job_id="not-hex")
    assert r.status_code == 422


def test_no_fused_risk_from_a_fusion_run_of_other_models(tmp_path):
    other = {"clinical": RUNS["clinical"], "ctnodule": "20261101-000000_older_nodules"}
    with make_client(tmp_path, served(tmp_path, fusion_inputs=other)) as client:
        job = upload(client).json()
        body = assess(client, ct_job_id=job["job_id"]).json()
        assert body["assessment"]["fused_risk"] is None
        assert body["assessment"]["ct_score"] is not None
        assert body["risk_basis"] == "clinical_risk"
        assert "trained on ctnodule run '20261101-000000_older_nodules'" in body["warnings"][0]
        assert "fusion" not in body["runs"]


# --- lists, stats, metrics -------------------------------------------------------------


def test_patients_list_with_their_latest_assessment(api):
    assess(api, code="A1", **dict.fromkeys(NUMERIC, -1.0))
    assess(api, code="B2")
    last = assess(api, code="A1", m9=3.0).json()["assessment"]
    upload(api, patient_code="C3")
    page = api.get("/api/patients", params={"limit": 2}).json()
    assert page["total"] == 3 and page["limit"] == 2 and page["offset"] == 0
    assert [p["code"] for p in page["items"]] == ["C3", "B2"]
    a1 = api.get("/api/patients", params={"offset": 2}).json()["items"][0]
    assert a1["code"] == "A1" and a1["n_assessments"] == 2
    assert a1["last_risk"] == pytest.approx(last["risk"]) and a1["last_risk_band"] == "high"
    c3 = page["items"][0]
    assert c3["n_assessments"] == 0 and c3["last_risk"] is None
    detail = api.get(f"/api/patients/{c3['id']}").json()
    assert detail["assessments"] == [] and detail["ct_jobs"][0]["status"] == "done"
    assert detail["ct_jobs"][0]["stage"] == "ctnodule"


def test_patients_are_searched_by_code(api):
    for code in ("ab-1", "AB_2", "cd-3", "xy9"):
        assert assess(api, code=code).status_code == 200
    found = api.get("/api/patients", params={"q": " ab "}).json()
    assert found["total"] == 2 and {p["code"] for p in found["items"]} == {"ab-1", "AB_2"}
    # LIKE wildcards in the search are taken literally.
    assert [p["code"] for p in api.get("/api/patients", params={"q": "_"}).json()["items"]] == [
        "AB_2"
    ]
    assert api.get("/api/patients", params={"q": "%"}).json()["total"] == 0
    empty = api.get("/api/patients", params={"q": "zz"}).json()
    assert empty["items"] == [] and empty["total"] == 0
    assert api.get("/api/patients", params={"q": "  "}).json()["total"] == 4
    assert api.get("/api/patients", params={"q": "a" * 65}).status_code == 422


def test_patients_are_sorted_with_missing_values_last(api):
    low = assess(api, code="b-low", **dict.fromkeys(NUMERIC, -1.0)).json()["assessment"]
    high = assess(api, code="a-high", m9=3.0).json()["assessment"]
    upload(api, patient_code="c-none")
    assert low["risk"] < high["risk"]

    def codes(**params):
        return [p["code"] for p in api.get("/api/patients", params=params).json()["items"]]

    assert codes() == ["c-none", "a-high", "b-low"]
    assert codes(sort="code", order="asc") == ["a-high", "b-low", "c-none"]
    assert codes(sort="code") == ["c-none", "b-low", "a-high"]
    assert codes(sort="last_risk") == ["a-high", "b-low", "c-none"]
    assert codes(sort="last_risk", order="asc") == ["b-low", "a-high", "c-none"]
    assert codes(sort="last_assessment") == ["a-high", "b-low", "c-none"]
    assert codes(sort="risk_band")[-1] == "c-none"
    assert codes(sort="risk_band", order="asc")[-1] == "c-none"
    assert codes(sort="code", order="asc", limit=1, offset=1) == ["b-low"]
    for params in ({"sort": "name"}, {"order": "up"}):
        assert api.get("/api/patients", params=params).status_code == 422


def test_assessments_are_paged_and_filtered(api):
    for i in range(5):
        assess(api, code=f"P{i}", **dict.fromkeys(NUMERIC, -1.0 if i % 2 else 2.0))
    page = api.get("/api/assessments", params={"limit": 2, "offset": 1}).json()
    assert page["total"] == 5 and [a["patient_code"] for a in page["items"]] == ["P3", "P2"]
    high = api.get("/api/assessments", params={"risk_band": "high"}).json()
    assert high["total"] == 3 and {a["risk_band"] for a in high["items"]} == {"high"}
    one = api.get("/api/assessments", params={"patient_id": 2}).json()
    assert one["total"] == 1 and one["items"][0]["patient_code"] == "P1"
    for params in ({"risk_band": "medium"}, {"limit": 0}, {"limit": 501}, {"offset": -1}):
        assert api.get("/api/assessments", params=params).status_code == 422


def test_stats_count_bands_weeks_jobs_and_means(api):
    risks = []
    for values in ({"m1": 2.0}, dict.fromkeys(NUMERIC, -1.0), dict.fromkeys(NUMERIC, -1.0)):
        risks.append(assess(api, **values).json()["assessment"]["risk"])
    upload(api)
    upload(api, nodules=[{"x": 5000.0, "y": 0.0, "z": 0.0}])
    stats = api.get("/api/stats", params={"weeks": 3}).json()
    assert stats["n_patients"] == 1 and stats["n_assessments"] == 3
    assert stats["risk_band_counts"] == {"low": 2, "intermediate": 0, "high": 1, "unbanded": 0}
    assert stats["risk_band_cutoffs"] == BANDS and stats["risk_band_note"] is None
    weeks = stats["assessments_per_week"]
    assert [w["count"] for w in weeks] == [0, 0, 3]
    assert date.fromisoformat(weeks[-1]["week_start"]).weekday() == 0
    assert stats["mean_risk"] == pytest.approx(np.mean(risks))
    assert stats["mean_clinical_risk"] == pytest.approx(np.mean(risks))
    assert stats["mean_fused_risk"] is None
    assert stats["ct_jobs"] == {"queued": 0, "running": 0, "done": 1, "failed": 1}
    assert api.get("/api/stats", params={"weeks": 0}).status_code == 422


def test_stats_of_an_empty_database(api):
    stats = api.get("/api/stats").json()
    assert stats["n_assessments"] == 0 and stats["mean_risk"] is None
    assert len(stats["assessments_per_week"]) == 12
    assert all(w["count"] == 0 for w in stats["assessments_per_week"])


def test_weekly_counts_keep_empty_weeks_and_drop_older_ones():
    now = datetime(2026, 12, 9, 15, tzinfo=UTC)  # a Wednesday
    times = [
        datetime(2026, 12, 7, 0, 0),  # Monday of this week (naive = UTC)
        datetime(2026, 12, 6, 23, 59),  # Sunday: last week
        datetime(2026, 11, 1),  # outside the 3 weeks
    ]
    counts = weekly_counts(times, 3, now)
    assert [(w.week_start, w.count) for w in counts] == [
        (date(2026, 11, 23), 0),
        (date(2026, 11, 30), 1),
        (date(2026, 12, 7), 1),
    ]
    assert weekly_counts([], 1, now)[0].count == 0
    with pytest.raises(ValueError):
        weekly_counts(times, 0, now)


def test_model_metrics_are_the_saved_test_metrics_with_curves(api):
    body = api.get("/api/model/metrics").json()
    stages = {s["stage"]: s for s in body["stages"]}
    assert list(stages) == ["clinical", "ct", "ctnodule", "fusion"]
    assert stages["ct"] == stages["ct"] | {"available": False, "reason": "serving.ct_run is null"}
    assert [stages[s]["stage_number"] for s in stages] == [1, 2, 2, 3]
    models = api.app.state.models
    for stage in ("clinical", "ctnodule", "fusion"):
        m = stages[stage]
        run = models.get(stage).run
        saved = json.loads((run.run_dir / "metrics.json").read_text())
        entry = saved["test_patient" if stage == "ctnodule" else "test"]
        assert m["available"] is True and m["run"] == run.name
        for key in ("auc", "auc_ci_low", "auc_ci_high", "brier", "n", "n_positive"):
            assert m[key] == pytest.approx(entry[key]), (stage, key)
        test = run.predictions.query("split == 'test'")
        roc = m["roc"]
        assert roc[0] == {"fpr": 0.0, "tpr": 0.0} and roc[-1] == {"fpr": 1.0, "tpr": 1.0}
        fpr, tpr = [p["fpr"] for p in roc], [p["tpr"] for p in roc]
        assert np.trapezoid(tpr, fpr) == pytest.approx(roc_auc_score(test["label"], test["prob"]))
        frac, mean = calibration_curve(test["label"], test["prob"], n_bins=5)
        assert [p["observed"] for p in m["calibration"]] == pytest.approx(list(frac))
        assert [p["mean_predicted"] for p in m["calibration"]] == pytest.approx(list(mean))
        assert sum(p["count"] for p in m["calibration"]) == len(test)
        assert m["calibration_bins"] == 5 and m["split"] == "test" and m["unit"] == "patient"
        assert m["pipeline_test"] is False and m["pipeline_test_reason"] is None
    assert stages["fusion"]["auc_difference"]["fusion_minus_clinical"]["delta"] == 0.05
    assert stages["clinical"]["auc_difference"] is None


def test_a_run_without_saved_metrics_is_reported_not_raised(tmp_path):
    models = served(tmp_path)
    (models.get("clinical").run.run_dir / "metrics.json").unlink()
    with make_client(tmp_path, models) as client:
        clinical = client.get("/api/model/metrics").json()["stages"][0]
        assert clinical["available"] is False and "no metrics.json" in clinical["reason"]
        assert clinical["run"] == RUNS["clinical"]


# --- storage and settings --------------------------------------------------------------


def test_data_persists_and_unfinished_jobs_fail_at_restart(tmp_path):
    with make_client(tmp_path) as client:
        assess(client, code="KEEP")
        with Session(client.app.state.dashboard.engine) as session:
            session.add(CTJob(id="b" * 32, patient_id=1, status="running", progress=0.4))
            session.commit()
    assert (tmp_path / "api" / "lungrisk.db").is_file()
    with make_client(tmp_path) as client:
        assert client.get("/api/patients").json()["items"][0]["code"] == "KEEP"
        job = client.get(f"/api/ct/jobs/{'b' * 32}").json()
        assert job["status"] == "failed" and job["error"] == "The API restarted"


def test_without_paths_the_data_is_temporary(tmp_path):
    cfg = {"seed": 7, "paths": {"reports_dir": str(tmp_path / "reports")}, "serving": {}}
    models = served(tmp_path)
    with TestClient(create_app(cfg, settings=settings(), load=lambda c: models)) as client:
        folder = Path(client.app.state.dashboard.scratch.name)
        assert client.app.state.dashboard.jobs_dir.is_relative_to(folder)
        assert assess(client).status_code == 200
    assert not folder.exists()


def test_settings_override_the_database_and_jobs_folder(tmp_path):
    url = f"sqlite:///{tmp_path / 'elsewhere' / 'x.db'}"
    s = settings(database_url=url, ct_jobs_dir=tmp_path / "jobs")
    state = setup_dashboard(app_cfg(tmp_path), s)
    try:
        assert (tmp_path / "elsewhere" / "x.db").is_file() and state.jobs_dir == tmp_path / "jobs"
    finally:
        state.close()


@pytest.mark.parametrize("where", ["database", "jobs"])
def test_per_patient_data_never_goes_under_reports(tmp_path, where):
    inside = tmp_path / "reports" / "api"
    s = (
        settings(database_url=f"sqlite:///{inside / 'x.db'}")
        if where == "database"
        else settings(ct_jobs_dir=inside)
    )
    with pytest.raises(ConfigError, match="per-patient"):
        setup_dashboard(app_cfg(tmp_path), s)


def test_settings_come_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("LUNGRISK_CORS_ORIGINS", "http://localhost:3000, https://dash.example/")
    monkeypatch.setenv("LUNGRISK_DATABASE_URL", "sqlite:///x.db")
    monkeypatch.setenv("LUNGRISK_SERVING_CONFIG", "configs/serving_demo.yaml")
    s = Settings(_env_file=None)
    assert s.cors_origins == ["http://localhost:3000", "https://dash.example"]
    assert s.database_url == "sqlite:///x.db" and s.serving_config == "configs/serving_demo.yaml"
    monkeypatch.setenv("LUNGRISK_CORS_ORIGINS", '["http://a.example"]')
    assert Settings(_env_file=None).cors_origins == ["http://a.example"]
    env = tmp_path / ".env"
    env.write_text("LUNGRISK_CT_JOBS_DIR=/tmp/jobs\n")
    assert Settings(_env_file=env).ct_jobs_dir == Path("/tmp/jobs")
    for bad in ("*", "localhost:3000"):
        monkeypatch.setenv("LUNGRISK_CORS_ORIGINS", bad)
        with pytest.raises(ValueError, match="http"):
            Settings(_env_file=None)


def test_request_values_and_file_names_are_not_logged(api, caplog):
    with caplog.at_level(logging.DEBUG):
        assess(api, code="PT-LOG", m1=0.123456789)
        upload(api, files=mhd_raw(), patient_code="PT-LOG")
        upload(api, nodules=[{"x": 5000.0, "y": 0.0, "z": 0.0}])
    for text in ("0.123456789", "Jane Doe", "PT-LOG", "5000"):
        assert text not in caplog.text


def test_the_database_stores_codes_not_names(api):
    assess(api, code="PT-7")
    with Session(api.app.state.dashboard.engine) as session:
        assert [p.code for p in session.exec(select(Patient)).all()] == ["PT-7"]
    assert set(Patient.model_fields) == {"id", "code", "age", "sex", "created_at"}


def test_times_are_utc(api):
    a = assess(api).json()["assessment"]
    created = datetime.fromisoformat(a["created_at"])
    assert created.utcoffset() == timedelta(0)
    assert abs(datetime.now(UTC) - created) < timedelta(minutes=5)
