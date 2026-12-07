"""The Streamlit app, with its API client replaced by a fake (no server, no models)."""

import base64
import io
from pathlib import Path
from typing import ClassVar

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from lungrisk.serving import client as api
from lungrisk.serving.common import BANNER, DISCLAIMER

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
TEST_METRICS = {"auc": 0.8, "auc_ci_low": 0.7, "auc_ci_high": 0.9, "ci_level": 0.95}


def png_b64() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), "white").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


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
        "reference_inputs": [{"name": "copd", "kind": "numeric", "categories": []}],
        "derived": {},
        "metrics": {"test": {**TEST_METRICS, "brier": 0.15, "n": 75}},
    },
    "ct": {"stage": "ct", "available": False, "run": None, "reason": "serving.ct_run is null"},
    "ctnodule": {
        "available": True,
        "stage": "ctnodule",
        "run": "run_nodule",
        "verified": True,
        "upload": {"max_upload_mb": 1024},
        "metrics": {"test_patient": {**TEST_METRICS, "brier": 0.2, "n": 40}},
    },
    "fusion": {
        "available": True,
        "stage": "fusion",
        "run": "run_fusion",
        "verified": True,
        "inputs": ["clinical", "ctnodule"],
        "input_runs": {"clinical": "run_clinical", "ctnodule": "run_nodule"},
        "metrics": {"test": {**TEST_METRICS, "brier": 0.1, "n": 75}},
    },
}
CLINICAL_RESULT = {
    "stage": "clinical",
    "run": "run_clinical",
    "probability": 0.25,
    "verified": True,
    "base_value": -1.0,
    "contributions": {"num_signal": 0.5, "cat_a": -0.2},
    "warnings": ["an unseen category"],
    "plcom2012": {
        "model": "PLCOm2012",
        "probability": 0.03,
        "horizon_years": 6,
        "note": None,
        "source": "a citation",
    },
    "top_factors": [
        {
            "feature": "num_signal",
            "value": "1.5",
            "shap": 0.5,
            "direction": "higher",
            "text": "num_signal = 1.5: associated with higher predicted risk",
        }
    ],
    "interpretation": "Positive SHAP values are associated with higher predicted risk",
    "waterfall_png": png_b64(),
}
NODULE_RESULT = {
    "stage": "ctnodule",
    "run": "run_nodule",
    "probability": 0.7,
    "verified": True,
    "warnings": [],
    "patient_score": "highest nodule probability",
    "nodules": [
        {"index": 1, "centre_mm": [1.0, 2.0, 3.0], "probability": 0.7, "gradcam_png": png_b64()},
        {"index": 2, "centre_mm": [4.0, 5.0, 6.0], "probability": 0.2, "gradcam_png": png_b64()},
    ],
    "target_layer": "layer4",
    "interpretation": "Bright regions are associated with higher predicted risk",
}


class FakeClient:
    url = None
    fail = None
    notice = None
    calls: ClassVar[list] = []

    def __init__(self, base_url, **kwargs):
        FakeClient.url = base_url

    def models(self):
        if FakeClient.fail:
            raise api.ApiError(FakeClient.fail)
        return {"models": MODELS, "notice": FakeClient.notice, "disclaimer": DISCLAIMER}

    def calibration_plot(self, stage):
        return None

    def predict_clinical(self, features, **kwargs):
        FakeClient.calls.append(("clinical", features))
        return CLINICAL_RESULT


@pytest.fixture
def app(monkeypatch):
    FakeClient.url, FakeClient.fail, FakeClient.notice, FakeClient.calls = None, None, None, []
    monkeypatch.setattr(api, "LungRiskClient", FakeClient)
    monkeypatch.setenv("LUNGRISK_API_URL", "http://api.test:1234")
    return AppTest.from_file(APP, default_timeout=30)


def test_banner_disclaimer_two_tabs_and_model_status(app):
    app.run()
    assert not app.exception
    assert app.error[0].value == BANNER
    assert BANNER == "Research decision-support prototype, not for clinical use"
    assert any(c.value == DISCLAIMER for c in app.caption)
    assert [t.label for t in app.tabs] == ["Patient details", "CT scan"]
    assert FakeClient.url == "http://api.test:1234"
    assert "run_clinical" in app.sidebar.success[0].value
    assert any("serving.ct_run is null" in w.value for w in app.sidebar.warning)
    assert any("AUC 0.800 (95% CI 0.700-0.900)" in c.value for c in app.caption)


def test_a_serving_notice_is_shown_on_the_page_and_in_the_sidebar(app):
    app.run()
    assert not any("SYNTHETIC" in w.value for w in app.warning)
    FakeClient.notice = "SYNTHETIC DEMO: made-up models"
    app.run()
    assert not app.exception
    assert app.error[0].value == BANNER  # the banner stays first
    assert any(w.value == FakeClient.notice for w in app.main.warning)
    assert any(w.value == FakeClient.notice for w in app.sidebar.warning)


def test_unreachable_api_still_shows_the_banner(app):
    FakeClient.fail = "Cannot reach the API"
    app.run()
    assert not app.exception
    assert app.error[0].value == BANNER
    assert "Cannot reach the API" in app.sidebar.error[0].value
    assert len(app.tabs) == 0


def test_patient_form_sends_every_model_field_and_shows_the_result_card(app):
    app.run()
    assert app.selectbox(key="clinical_cat_a").options == ["(unknown)", "x", "y"]
    assert app.number_input(key="clinical_copd").label == "copd (PLCOm2012 only)"
    app.number_input(key="clinical_num_signal").set_value(1.5)
    submit = next(b for b in app.button if b.label == "Estimate")
    submit.click().run()
    assert not app.exception
    # Unknown model inputs are sent as null; an empty PLCOm2012-only input is left out.
    assert FakeClient.calls == [("clinical", {"num_signal": 1.5, "cat_a": None})]
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Model predicted risk"] == "25.0%"
    assert metrics["PLCOm2012 (6-year risk)"] == "3.0%"
    assert any("associated with higher predicted risk (+0.500)" in m.value for m in app.markdown)
    assert any(w.value == "an unseen category" for w in app.warning)
    assert len(app.get("image")) == 1  # the waterfall figure


def test_ct_tab_shows_the_nodule_card_with_one_grad_cam_image_per_nodule(app):
    app.session_state["ctnodule_result"] = NODULE_RESULT
    app.run()
    assert not app.exception
    score = next(b for b in app.button if b.label == "Score nodules")
    assert score.disabled  # no scan uploaded yet
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Patient score (highest nodule probability)"] == "70.0%"
    assert any("**Nodule 2** at (4.0, 5.0, 6.0) mm" in m.value for m in app.markdown)
    assert len(app.get("image")) == 2
    assert not any(b.label == "Score the whole scan" for b in app.button)  # not served


def test_combined_card_waits_for_both_estimates(app):
    app.run()
    assert any("Get the Clinical and CT nodules estimate first" in i.value for i in app.info)
