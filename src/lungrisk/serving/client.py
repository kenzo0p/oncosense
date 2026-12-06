"""HTTP client for the lungrisk API (used by the Streamlit app; needs only ``requests``).

``session`` may be any object with a ``requests``-style ``request(method, url, ...)``,
such as FastAPI's ``TestClient`` in tests. Tests in ``tests/test_serving_client.py``.
"""

from __future__ import annotations

from typing import Any, BinaryIO

import requests

DEFAULT_URL = "http://127.0.0.1:8000"


class ApiError(RuntimeError):
    """The API refused a request or could not be reached (``status`` is then ``None``)."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


def _detail(response: Any) -> str:
    try:
        detail = response.json().get("detail")
    except ValueError:
        return response.text[:300] or f"HTTP {response.status_code}"
    if isinstance(detail, list):  # request validation errors
        parts = []
        for err in detail:
            loc = ".".join(str(x) for x in err.get("loc", [])[1:])
            parts.append(f"{loc}: {err.get('msg')}" if loc else str(err.get("msg")))
        return "; ".join(parts)
    return str(detail)


class LungRiskClient:
    def __init__(
        self,
        base_url: str = DEFAULT_URL,
        *,
        session: Any | None = None,
        timeout: float = 60.0,
        ct_timeout: float = 900.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.session = session if session is not None else requests.Session()
        self.timeout = timeout
        self.ct_timeout = ct_timeout

    def _request(self, method: str, path: str, *, timeout: float | None = None, **kwargs: Any):
        try:
            response = self.session.request(
                method, self.base_url + path, timeout=timeout or self.timeout, **kwargs
            )
        except requests.RequestException as exc:
            reason = f"Cannot reach the API at {self.base_url} ({type(exc).__name__})"
            raise ApiError(reason) from exc
        if response.status_code >= 400:
            raise ApiError(_detail(response), status=response.status_code)
        return response

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health").json()

    def models(self) -> dict[str, Any]:
        return self._request("GET", "/models").json()

    def calibration_plot(self, stage: str) -> bytes | None:
        """PNG of the served run's test-set calibration plot, or ``None`` if it has none."""
        try:
            return self._request("GET", f"/models/{stage}/calibration").content
        except ApiError as exc:
            if exc.status == 404:
                return None
            raise

    def predict_clinical(self, features: dict[str, Any], *, explain: bool = True) -> dict:
        body = {"features": features, "explain": explain}
        return self._request("POST", "/predict/clinical", json=body).json()

    def predict_ct(self, filename: str, data: bytes | BinaryIO) -> dict[str, Any]:
        files = {"file": (filename, data, "application/octet-stream")}
        return self._request("POST", "/predict/ct", files=files, timeout=self.ct_timeout).json()

    def predict_fusion(self, probabilities: dict[str, float], *, explain: bool = True) -> dict:
        body = {"probabilities": probabilities, "explain": explain}
        return self._request("POST", "/predict/fusion", json=body).json()
