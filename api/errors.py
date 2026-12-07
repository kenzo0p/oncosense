"""One error format for every endpoint: ``{"detail": text, "code": word, "disclaimer"}``.

``detail`` is a sentence for people; ``code`` a stable word for programs (the dashboard).
Request validation errors also list ``errors``: ``"field.path: message"`` in words, with
no request values echoed.
"""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException
from pydantic import BaseModel

from lungrisk.serving.common import DISCLAIMER

CODES = {
    400: "bad_request",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    413: "upload_too_large",
    415: "unsupported_media_type",
    422: "invalid_input",
    500: "internal_error",
    503: "model_unavailable",
    504: "timeout",
}
VALIDATION_CODE = "validation_error"


def code_for(status: int) -> str:
    return CODES.get(status, "server_error" if status >= 500 else "http_error")


class APIError(HTTPException):
    """An HTTP error with an explicit ``code`` (default: from the status)."""

    def __init__(self, status: int, detail: str, code: str | None = None) -> None:
        super().__init__(status, detail)
        self.code = code or code_for(status)


class ErrorResponse(BaseModel):
    detail: str
    code: str
    errors: list[str] | None = None  # request validation errors, in words
    disclaimer: str = DISCLAIMER


def error_body(detail: Any, code: str, errors: list[str] | None = None) -> dict[str, Any]:
    body = ErrorResponse(detail=str(detail), code=code, errors=errors)
    return body.model_dump(exclude_none=True)


_DESCRIPTIONS = {
    404: "Not found",
    409: "Not possible in the current state (e.g. a CT job that is not done)",
    413: "Upload too large",
    415: "Unsupported file type",
    422: "Invalid request (validation_error) or input the model cannot take",
    503: "The model needed is not served",
}


def error_responses(*statuses: int) -> dict[int | str, dict[str, Any]]:
    """OpenAPI ``responses`` entries in the error format, for route declarations."""
    return {
        s: {"model": ErrorResponse, "description": _DESCRIPTIONS.get(s, "Error")} for s in statuses
    }
