"""The HTTP client used by the Streamlit app, against the real API (through TestClient)."""

import pytest
from conftest import make_clinical_df, train_tabular_stages
from fastapi.testclient import TestClient

from api.main import create_app
from lungrisk.serving.client import ApiError, LungRiskClient, _detail

GOOD = {"num_signal": 0.5, "num_noise": None, "cat_a": "x"}


class SessionAdapter:
    """TestClient as a requests-style session; TestClient does not take ``timeout``."""

    def __init__(self, http):
        self.http = http

    def request(self, method, url, *, timeout=None, **kwargs):
        assert timeout and timeout > 0
        return self.http.request(method, url, **kwargs)


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    cfg, _ = train_tabular_stages(tmp_path_factory.mktemp("client"), make_clinical_df())
    serving = {"clinical_run": "latest", "ct_run": None, "fusion_run": None, "background_size": 50}
    with TestClient(create_app({**cfg, "serving": serving})) as http:
        yield LungRiskClient("http://testserver/", session=SessionAdapter(http))


def test_health_and_models(client):
    assert client.health()["models"]["clinical"]["available"] is True
    models = client.models()["models"]
    assert models["ct"] == {
        "stage": "ct",
        "available": False,
        "run": None,
        "reason": "serving.ct_run is null",
    }


def test_predict_clinical(client):
    out = client.predict_clinical(GOOD)
    assert 0 < out["probability"] < 1 and set(out["contributions"]) == set(GOOD)
    assert client.predict_clinical(GOOD, explain=False)["contributions"] is None


def test_errors_carry_the_status_and_a_readable_detail(client):
    with pytest.raises(ApiError) as exc:
        client.predict_clinical({**GOOD, "num_signal": True})
    assert exc.value.status == 422
    assert str(exc.value) == "features.num_signal: must be a number, text or null, not bool"
    with pytest.raises(ApiError, match="Missing feature") as exc:
        client.predict_clinical({"num_signal": 1.0})
    with pytest.raises(ApiError, match=r"serving\.ct_run is null") as exc:
        client.predict_ct_scan([("scan.nii.gz", b"x")])
    assert exc.value.status == 503
    with pytest.raises(ApiError, match="ctnodule model is not available") as exc:
        client.predict_ct([("a.mhd", b"x"), ("a.raw", b"y")], [{"x": 0.0, "y": 0.0, "z": 0.0}])
    assert exc.value.status == 503
    with pytest.raises(ApiError) as exc:
        client.predict_fusion({"clinical": 0.1, "ct": 0.2})
    assert exc.value.status == 503


def test_calibration_plot(client):
    assert client.calibration_plot("clinical").startswith(b"\x89PNG")
    with pytest.raises(ApiError):
        client.calibration_plot("ct")  # 503: not served


def test_unreachable_api_is_an_api_error_without_status():
    client = LungRiskClient("http://127.0.0.1:9", timeout=2)  # nothing listens on port 9
    with pytest.raises(ApiError, match=r"Cannot reach the API at http://127\.0\.0\.1:9") as exc:
        client.health()
    assert exc.value.status is None


class FakeResponse:
    def __init__(self, status_code, text):
        self.status_code, self.text = status_code, text

    def json(self):
        raise ValueError("not JSON")


def test_non_json_error_bodies_are_shown_as_text():
    assert _detail(FakeResponse(502, "Bad gateway")) == "Bad gateway"
    assert _detail(FakeResponse(502, "")) == "HTTP 502"
