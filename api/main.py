"""LungRisk REST API: serves the trained Stage 1-3 runs (``lungrisk.serving``).

Run with ``make api`` (uvicorn; docs at http://127.0.0.1:8000/docs). Settings come from
``configs/serving.yaml``, or the file named by ``LUNGRISK_SERVING_CONFIG``.

This process holds the clinical and fusion models (scikit-learn / xgboost, shap) and
never imports torch; the CT model runs in a separate worker process (see CLAUDE.md).
Request bodies (clinical values, scans) are not logged or stored.

Research prototype. Not a medical device; not for clinical use.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, StrictFloat, StrictInt, StrictStr
from starlette.exceptions import HTTPException as StarletteHTTPException

from lungrisk import __version__
from lungrisk.common.config import load_config
from lungrisk.common.log import get_logger
from lungrisk.serving.common import DISCLAIMER, STAGES, Prediction
from lungrisk.serving.registry import ServedModels, load_models

logger = get_logger(__name__)

CONFIG_ENV = "LUNGRISK_SERVING_CONFIG"
DEFAULT_CONFIG = "configs/serving.yaml"
CT_UPLOAD_PATH = "/predict/ct"
_MULTIPART_SLACK = 1 << 20  # form boundaries and headers around the uploaded file

Stage = Literal["clinical", "ct", "fusion"]


class ClinicalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Raw input columns of the served run (GET /models); null = unknown (imputed).
    features: dict[str, StrictFloat | StrictInt | StrictStr | None]
    explain: bool = True


class FusionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # One probability per input stage, from the served clinical and CT models.
    probabilities: dict[str, StrictFloat | StrictInt]
    explain: bool = True


class PredictionResponse(BaseModel):
    stage: Stage
    run: str
    probability: float
    verified: bool  # the served model reproduced its run's saved test predictions
    base_value: float | None = None
    contributions: dict[str, float] | None = None
    contributions_unit: str | None = None
    warnings: list[str] = []
    disclaimer: str = DISCLAIMER


def _models(request: Request) -> ServedModels:
    return request.app.state.models


def _served(request: Request, stage: str) -> Any:
    models = _models(request)
    model = models.get(stage)
    if model is None:
        status = models.status.get(stage)
        reason = status.reason if status is not None else "not configured"
        raise HTTPException(503, f"The {stage} model is not available: {reason}")
    return model


def _response(model: Any, pred: Prediction) -> PredictionResponse:
    return PredictionResponse(
        stage=model.stage,
        run=model.run.name,
        probability=pred.probability,
        verified=model.verified,
        base_value=pred.base_value,
        contributions=pred.contributions,
        contributions_unit="SHAP value, log-odds" if pred.contributions is not None else None,
        warnings=pred.warnings,
    )


def _predict(model: Any, fn: Callable[[], Prediction]) -> PredictionResponse:
    try:
        return _response(model, fn())
    except ValueError as exc:  # input the model cannot take
        raise HTTPException(422, str(exc)) from exc


def create_app(config: dict[str, Any] | str | Path | None = None) -> FastAPI:
    """The API; models are loaded at startup from ``config`` (a dict or a YAML path)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg = (
            config
            if isinstance(config, dict)
            else load_config(config or os.environ.get(CONFIG_ENV, DEFAULT_CONFIG))
        )
        models = load_models(cfg)
        app.state.models = models
        ct = models.get("ct")
        app.state.max_upload_bytes = ct.max_upload_bytes if ct is not None else None
        try:
            yield
        finally:
            models.close()

    app = FastAPI(
        title="LungRisk API",
        version=__version__,
        description=f"Lung cancer risk models. {DISCLAIMER}",
        lifespan=lifespan,
    )

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(
            {"detail": exc.detail, "disclaimer": DISCLAIMER},
            status_code=exc.status_code,
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            {"detail": jsonable_encoder(exc.errors()), "disclaimer": DISCLAIMER},
            status_code=422,
        )

    @app.middleware("http")
    async def limit_upload(request: Request, call_next: Callable) -> Any:
        # Refuse an oversized scan before its body is read (save_upload checks it again).
        limit = getattr(request.app.state, "max_upload_bytes", None)
        length = request.headers.get("content-length", "")
        if (
            request.url.path == CT_UPLOAD_PATH
            and limit
            and length.isdigit()
            and int(length) > limit + _MULTIPART_SLACK
        ):
            return JSONResponse(
                {
                    "detail": f"Upload is larger than the limit of {limit / 2**20:.0f} MB",
                    "disclaimer": DISCLAIMER,
                },
                status_code=413,
            )
        return await call_next(request)

    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        status = _models(request).status
        return {
            "status": "ok",
            "version": __version__,
            "models": {s: status[s].to_dict() for s in STAGES if s in status},
            "disclaimer": DISCLAIMER,
        }

    @app.get("/models")
    def models(request: Request) -> dict[str, Any]:
        served = _models(request)
        out = {}
        for stage in STAGES:
            model = served.get(stage)
            if model is not None:
                out[stage] = {"available": True, **model.info()}
            elif stage in served.status:
                out[stage] = {"stage": stage, **served.status[stage].to_dict()}
        return {"models": out, "disclaimer": DISCLAIMER}

    @app.get("/models/{stage}/calibration", response_class=FileResponse)
    def calibration(request: Request, stage: Stage) -> FileResponse:
        """The served run's test-set calibration plot (aggregate; no per-patient data)."""
        model = _served(request, stage)
        path = model.run.run_dir / "figures" / "calibration_test.png"
        if not path.is_file():
            raise HTTPException(404, f"Run {model.run.name!r} has no test calibration plot")
        return FileResponse(path, media_type="image/png")

    @app.post("/predict/clinical")
    def predict_clinical(request: Request, body: ClinicalRequest) -> PredictionResponse:
        model = _served(request, "clinical")
        return _predict(model, lambda: model.predict(body.features, explain=body.explain))

    @app.post("/predict/fusion")
    def predict_fusion(request: Request, body: FusionRequest) -> PredictionResponse:
        model = _served(request, "fusion")
        return _predict(model, lambda: model.predict(body.probabilities, explain=body.explain))

    @app.post(CT_UPLOAD_PATH)
    def predict_ct(request: Request, file: Annotated[UploadFile, File()]) -> PredictionResponse:
        from lungrisk.serving.ct_service import UploadError, WorkerError  # no torch

        model = _served(request, "ct")
        try:
            pred = model.predict_upload(file.file, file.filename)
        except UploadError as exc:
            raise HTTPException(exc.status, str(exc)) from exc
        except WorkerError as exc:
            if exc.kind == "scan":
                raise HTTPException(422, str(exc)) from exc
            logger.error("CT worker error: %s", exc)
            raise HTTPException(500, "The CT model failed on this scan") from exc
        except TimeoutError as exc:
            raise HTTPException(504, str(exc)) from exc
        return _response(model, pred)

    return app


app = create_app()
