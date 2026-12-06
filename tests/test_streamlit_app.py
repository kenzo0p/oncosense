"""The Streamlit app, with its API client replaced by a fake (no server, no models)."""

from pathlib import Path
from typing import ClassVar

import pytest
from streamlit.testing.v1 import AppTest

from lungrisk.serving import client as api
from lungrisk.serving.common import DISCLAIMER

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
TEST_METRICS = {"auc": 0.8, "auc_ci_low": 0.7, "auc_ci_high": 0.9, "ci_level": 0.95}
MODELS = {
    "clinical": {
        "available": True,
        "stage": "clinical",
        "run": "run_clinical",
        "verified": True,
        "inputs": [
            {"name": "num_signal", "kind": "numeric", "categories": []},
            {"name": "cat_a", "kind": "categorical", "categories": ["x", "y"]},
        ],
        "derived": {},
        "metrics": {"test": {**TEST_METRICS, "brier": 0.15, "n": 75}},
    },
    "ct": {"stage": "ct", "available": False, "run": None, "reason": "serving.ct_run is null"},
    "fusion": {
        "available": True,
        "stage": "fusion",
        "run": "run_fusion",
        "verified": True,
        "inputs": ["clinical", "ct"],
        "input_runs": {"clinical": "run_clinical", "ct": "run_ct"},
        "metrics": {"test": {**TEST_METRICS, "brier": 0.1, "n": 75}},
    },
}


class FakeClient:
    url = None
    fail = None
    calls: ClassVar[list] = []

    def __init__(self, base_url, **kwargs):
        FakeClient.url = base_url

    def models(self):
        if FakeClient.fail:
            raise api.ApiError(FakeClient.fail)
        return {"models": MODELS, "disclaimer": DISCLAIMER}

    def calibration_plot(self, stage):
        return None

    def predict_clinical(self, features, *, explain=True):
        FakeClient.calls.append(("clinical", features))
        return {
            "stage": "clinical",
            "run": "run_clinical",
            "probability": 0.25,
            "verified": True,
            "base_value": -1.0,
            "contributions": {"num_signal": 0.5, "cat_a": -0.2},
            "warnings": ["an unseen category"],
        }


@pytest.fixture
def app(monkeypatch):
    FakeClient.url, FakeClient.fail, FakeClient.calls = None, None, []
    monkeypatch.setattr(api, "LungRiskClient", FakeClient)
    monkeypatch.setenv("LUNGRISK_API_URL", "http://api.test:1234")
    return AppTest.from_file(APP, default_timeout=30)


def test_disclaimer_and_model_status_are_shown(app):
    app.run()
    assert not app.exception
    assert app.error[0].value == DISCLAIMER
    assert FakeClient.url == "http://api.test:1234"
    assert "run_clinical" in app.sidebar.success[0].value
    assert any("serving.ct_run is null" in w.value for w in app.sidebar.warning)
    assert any("AUC 0.800 (95% CI 0.700-0.900)" in c.value for c in app.caption)


def test_unreachable_api_still_shows_the_disclaimer(app):
    FakeClient.fail = "Cannot reach the API"
    app.run()
    assert not app.exception
    assert app.error[0].value == DISCLAIMER
    assert "Cannot reach the API" in app.sidebar.error[0].value
    assert len(app.tabs) == 0


def test_clinical_form_sends_every_field_with_unknowns_as_null(app):
    app.run()
    assert app.selectbox(key="clinical_cat_a").options == ["(unknown)", "x", "y"]
    app.number_input(key="clinical_num_signal").set_value(1.5)
    submit = next(b for b in app.button if b.label == "Estimate")
    submit.click().run()
    assert not app.exception
    assert FakeClient.calls == [("clinical", {"num_signal": 1.5, "cat_a": None})]
    assert app.metric[0].value == "25.0%"
    assert any(w.value == "an unseen category" for w in app.warning)


def test_combined_tab_waits_for_both_estimates(app):
    app.run()
    assert any("Get the Clinical and CT scan estimate first" in i.value for i in app.info)
