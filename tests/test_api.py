from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_without_model_returns_503():
    r = client.post(
        "/predict/clinical", json={"age_years": 60, "cigarettes_per_day": 20, "years_smoked": 30}
    )
    assert r.status_code == 503


def test_predict_validates_input():
    r = client.post(
        "/predict/clinical", json={"age_years": -1, "cigarettes_per_day": 20, "years_smoked": 30}
    )
    assert r.status_code == 422
