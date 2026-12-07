"""LungRisk REST API: serves the trained Stage 1-3 runs (``lungrisk.serving``).

Run with ``make api`` (uvicorn; docs at http://127.0.0.1:8000/docs). Models and thresholds
come from ``configs/serving.yaml``, or the file named by ``LUNGRISK_SERVING_CONFIG``;
deployment settings (database, CORS origins) from the environment or ``.env``
(``api.settings``). Every model is loaded once, at startup.

``/api/...`` (``api.dashboard``) serves the Next.js dashboard: assessments saved per
patient, CT jobs with progress and Grad-CAM slices, statistics and model metrics. The
endpoints below serve the Streamlit app.

* ``POST /predict/clinical``: patient details (JSON) -> the clinical model's risk,
  PLCOm2012's risk, the top SHAP factors in words and a waterfall figure.
* ``POST /predict/ct``: a scan (``.mhd`` + ``.raw``, a ``.zip`` of one DICOM series, or
  one ``.nii`` / ``.nii.gz`` / ``.nrrd`` / ``.mha`` file) and nodule centres (world mm)
  -> each nodule's malignancy score with its Grad-CAM image, and the patient score.
* ``POST /predict/ct/scan``: a scan -> the whole-scan model's probability.
* ``POST /predict/fusion``: the input stages' probabilities -> the combined one.

``serving.notice`` (set in ``configs/serving_demo.yaml``, the synthetic demo of
``make demo``) is returned by /health, /models and every prediction as ``notice``.
Errors have one format: ``{"detail": text, "code": word, "disclaimer"}`` (``api.errors``).

This process holds the clinical and fusion models (scikit-learn / xgboost, shap) and
never imports torch; the CT models run in separate worker processes (see CLAUDE.md).
Request bodies (clinical values, scans, file names) are never logged. Only ``/api``
stores assessments (in the API's database, under the gitignored ``paths.api_dir``);
uploaded scans are deleted once scored.

Research prototype. Not a medical device; not for clinical use.
"""

from __future__ import annotations

import base64
import math
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    TypeAdapter,
    ValidationError,
)
from starlette.exceptions import HTTPException as StarletteHTTPException

from api.dashboard import CT_UPLOAD_PATH, setup_dashboard
from api.dashboard import router as dashboard_router
from api.errors import VALIDATION_CODE, code_for, error_body, error_responses
from api.schemas import (
    Coordinate,
    FeatureValue,
    HealthResponse,
    ModelsResponse,
    readable_errors,
)
from api.settings import DEFAULT_CONFIG, Settings
from lungrisk import __version__
from lungrisk.common.config import load_config
from lungrisk.common.log import get_logger
from lungrisk.explain.wording import GRAD_CAM_INTERPRETATION
from lungrisk.serving.common import DISCLAIMER, NODULE_STAGE, STAGES, Prediction
from lungrisk.serving.registry import ServedModels, load_models
from lungrisk.serving.tabular import MAX_TOP_FACTORS, TOP_FACTORS

logger = get_logger(__name__)

CONFIG_ENV = "LUNGRISK_SERVING_CONFIG"  # Settings.serving_config
__all__ = ["CONFIG_ENV", "DEFAULT_CONFIG", "app", "create_app", "serving_notice"]
CT_NODULES_PATH = "/predict/ct"
CT_SCAN_PATH = "/predict/ct/scan"
UPLOAD_PATHS = (CT_NODULES_PATH, CT_SCAN_PATH, CT_UPLOAD_PATH)
_MULTIPART_SLACK = 1 << 20  # form boundaries, headers and fields around the uploaded files

Stage = Literal["clinical", "ct", "ctnodule", "fusion"]


# --- request validation --------------------------------------------------------------


class ClinicalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Raw input columns of the served run (GET /models: inputs, and optionally
    # reference_inputs for PLCOm2012); null = unknown (imputed as in training).
    features: dict[str, FeatureValue]
    explain: bool = True
    top_k: int = Field(TOP_FACTORS, ge=1, le=MAX_TOP_FACTORS)  # factors listed
    figure: bool = True  # include the waterfall figure (base64 PNG)


class FusionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # One probability per input stage, from the served clinical and CT models.
    probabilities: dict[str, StrictFloat | StrictInt]
    explain: bool = True


class NoduleCentre(BaseModel):
    """A nodule centre in world coordinates (mm), as in the LUNA16 / LUNA25 annotations."""

    model_config = ConfigDict(extra="forbid")
    x: Coordinate
    y: Coordinate
    z: Coordinate


_CENTRES = TypeAdapter(list[NoduleCentre])
NODULES_HELP = (
    'JSON list of nodule centres in world coordinates (mm), e.g. [{"x": -80.5, "y": 42.0, '
    '"z": -150.25}]'
)


def parse_centres(text: str) -> list[list[float]]:
    """The ``nodules`` form field -> ``[[x, y, z], ...]``; 422 with the field's path."""
    try:
        centres = _CENTRES.validate_json(text)
    except ValidationError as exc:
        raise RequestValidationError(
            [
                {"type": e["type"], "loc": ("body", "nodules", *e["loc"]), "msg": e["msg"]}
                for e in exc.errors(include_url=False, include_input=False)
            ]
        ) from exc
    if not centres:
        raise RequestValidationError(
            [{"type": "too_short", "loc": ("body", "nodules"), "msg": "Give at least one"}]
        )
    return [[c.x, c.y, c.z] for c in centres]


# --- responses -----------------------------------------------------------------------


class PredictionResponse(BaseModel):
    stage: Stage
    run: str
    probability: float
    verified: bool  # the served model reproduced its run's saved test predictions
    base_value: float | None = None
    contributions: dict[str, float] | None = None
    contributions_unit: str | None = None
    warnings: list[str] = []
    notice: str | None = None  # serving.notice, e.g. that the models are a synthetic demo
    disclaimer: str = DISCLAIMER


class ReferenceRisk(BaseModel):
    model: str
    probability: float | None  # null: see note
    horizon_years: int
    note: str | None = None
    source: str


class Factor(BaseModel):
    feature: str
    value: str
    shap: float  # log-odds
    direction: Literal["higher", "lower", "none"]
    text: str


class ClinicalResponse(PredictionResponse):
    """``probability``: the clinical model's predicted risk."""

    plcom2012: ReferenceRisk
    top_factors: list[Factor] | None = None
    interpretation: str | None = None
    waterfall_png: str | None = None  # base64


class NoduleResult(BaseModel):
    index: int
    centre_mm: list[float]
    probability: float
    gradcam_png: str  # base64; three orthogonal slices through the nodule centre


class NoduleResponse(PredictionResponse):
    """``probability``: the patient score (the highest nodule probability)."""

    patient_score: str
    nodules: list[NoduleResult]
    target_layer: str
    interpretation: str = GRAD_CAM_INTERPRETATION


def _b64(png: bytes) -> str:
    return base64.b64encode(png).decode("ascii")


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


def _notice(request: Request) -> str | None:
    return getattr(request.app.state, "notice", None)


def _fields(request: Request, model: Any, pred: Prediction) -> dict[str, Any]:
    return {
        "stage": model.stage,
        "run": model.run.name,
        "probability": pred.probability,
        "verified": model.verified,
        "base_value": pred.base_value,
        "contributions": pred.contributions,
        "contributions_unit": "SHAP value, log-odds" if pred.contributions is not None else None,
        "warnings": pred.warnings,
        "notice": _notice(request),
    }


def _predict(fn: Callable[[], Any]) -> Any:
    try:
        return fn()
    except ValueError as exc:  # input the model cannot take
        raise HTTPException(422, str(exc)) from exc


def _ct_call(fn: Callable[[], Prediction]) -> Prediction:
    from lungrisk.serving.ct_service import UploadError, WorkerError  # no torch

    try:
        return fn()
    except UploadError as exc:
        raise HTTPException(exc.status, str(exc)) from exc
    except WorkerError as exc:
        if exc.kind == "scan":
            raise HTTPException(422, str(exc)) from exc
        logger.error("CT worker error: %s", exc)
        raise HTTPException(500, "The CT model failed on this scan") from exc
    except TimeoutError as exc:
        raise HTTPException(504, str(exc)) from exc


def serving_notice(cfg: dict[str, Any]) -> str | None:
    """``serving.notice``: text added to /health, /models and every prediction (e.g. that
    the served models are the synthetic demo of ``make demo``), or None."""
    notice = (cfg.get("serving") or {}).get("notice")
    if notice is not None and (not isinstance(notice, str) or not notice.strip()):
        raise ValueError("serving.notice must be non-empty text or null")
    return notice.strip() if notice is not None else None


def create_app(
    config: dict[str, Any] | str | Path | None = None,
    *,
    settings: Settings | None = None,
    load: Callable[[dict[str, Any]], ServedModels] = load_models,
) -> FastAPI:
    """The API; models are loaded at startup (``load``, default :func:`load_models`) from
    ``config`` (a dict or a YAML path; default ``settings.serving_config``). ``settings``
    default to the environment and ``.env``."""
    settings = settings if settings is not None else Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg = config if isinstance(config, dict) else load_config(config or settings.serving_config)
        app.state.notice = serving_notice(cfg)
        app.state.dashboard = setup_dashboard(cfg, settings)
        models = load(cfg)
        app.state.models = models
        limits = [
            m.max_upload_bytes for s in ("ct", NODULE_STAGE) if (m := models.get(s)) is not None
        ]
        app.state.max_upload_bytes = max(limits) if limits else None
        try:
            yield
        finally:
            models.close()
            app.state.dashboard.close()

    app = FastAPI(
        title="LungRisk API",
        version=__version__,
        description=f"Lung cancer risk models. {DISCLAIMER}",
        lifespan=lifespan,
    )

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = getattr(exc, "code", None) or code_for(exc.status_code)
        return JSONResponse(
            error_body(exc.detail, code),
            status_code=exc.status_code,
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        words = readable_errors([dict(e) for e in exc.errors()])
        detail = "; ".join(words) or "Invalid request"
        return JSONResponse(error_body(detail, VALIDATION_CODE, words), status_code=422)

    @app.middleware("http")
    async def limit_upload(request: Request, call_next: Callable) -> Any:
        # Refuse an oversized scan before its body is read (save_uploads checks it again).
        limit = getattr(request.app.state, "max_upload_bytes", None)
        length = request.headers.get("content-length", "")
        if (
            request.url.path in UPLOAD_PATHS
            and limit
            and length.isdigit()
            and int(length) > limit + _MULTIPART_SLACK
        ):
            return JSONResponse(
                error_body(
                    f"Upload is larger than the limit of {limit / 2**20:.0f} MB", code_for(413)
                ),
                status_code=413,
            )
        return await call_next(request)

    # Outermost, so error answers carry the CORS headers too. Credentials (cookies) are
    # not used: the API has no sign-in.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    app.include_router(dashboard_router)

    @app.get("/health")
    def health(request: Request) -> HealthResponse:
        status = _models(request).status
        return HealthResponse(
            status="ok",
            version=__version__,
            models={s: status[s].to_dict() for s in STAGES if s in status},
            notice=_notice(request),
        )

    @app.get("/models")
    def models(request: Request) -> ModelsResponse:
        served = _models(request)
        out = {}
        for stage in STAGES:
            model = served.get(stage)
            if model is not None:
                out[stage] = {"available": True, **model.info()}
            elif stage in served.status:
                out[stage] = {"stage": stage, **served.status[stage].to_dict()}
        return ModelsResponse(models=out, notice=_notice(request))

    @app.get(
        "/models/{stage}/calibration",
        response_class=FileResponse,
        responses={
            200: {"content": {"image/png": {}}, "description": "The calibration plot"},
            **error_responses(404, 422, 503),
        },
    )
    def calibration(request: Request, stage: Stage) -> FileResponse:
        """The served run's test-set calibration plot (aggregate; no per-patient data)."""
        model = _served(request, stage)
        name = getattr(model, "calibration_figure", "calibration_test.png")
        path = model.run.run_dir / "figures" / name
        if not path.is_file():
            raise HTTPException(404, f"Run {model.run.name!r} has no test calibration plot")
        return FileResponse(path, media_type="image/png")

    @app.post("/predict/clinical", responses=error_responses(422, 503))
    def predict_clinical(request: Request, body: ClinicalRequest) -> ClinicalResponse:
        model = _served(request, "clinical")
        for name, value in body.features.items():
            if isinstance(value, float) and not math.isfinite(value):
                raise HTTPException(422, f"'{name}' must be a finite number or null")
        pred = _predict(
            lambda: model.predict(
                body.features, explain=body.explain, top_k=body.top_k, figure=body.figure
            )
        )
        d = pred.details
        return ClinicalResponse(
            **_fields(request, model, pred),
            plcom2012=d["plcom2012"],
            top_factors=d.get("top_factors"),
            interpretation=d.get("interpretation"),
            waterfall_png=d.get("waterfall_png"),
        )

    @app.post("/predict/fusion", responses=error_responses(422, 503))
    def predict_fusion(request: Request, body: FusionRequest) -> PredictionResponse:
        model = _served(request, "fusion")
        pred = _predict(lambda: model.predict(body.probabilities, explain=body.explain))
        return PredictionResponse(**_fields(request, model, pred))

    @app.post(CT_NODULES_PATH, responses=error_responses(413, 415, 422, 503))
    def predict_ct(
        request: Request,
        files: Annotated[
            list[UploadFile],
            File(
                description="The scan: a .mhd with its .raw, a .zip of one DICOM series, "
                "or one .nii / .nii.gz / .nrrd / .mha file"
            ),
        ],
        nodules: Annotated[str, Form(description=NODULES_HELP)],
    ) -> NoduleResponse:
        model = _served(request, NODULE_STAGE)
        centres = parse_centres(nodules)
        uploads = [(f.file, f.filename) for f in files]
        pred = _ct_call(lambda: model.predict_upload(uploads, centres))
        return NoduleResponse(
            **_fields(request, model, pred),
            patient_score=pred.details["patient_score"],
            nodules=[
                NoduleResult(
                    index=n["index"],
                    centre_mm=n["centre_mm"],
                    probability=n["probability"],
                    gradcam_png=_b64(n["png"]),
                )
                for n in pred.details["nodules"]
            ],
            target_layer=model.target_layer,
        )

    @app.post(CT_SCAN_PATH, responses=error_responses(413, 415, 422, 503))
    def predict_ct_scan(
        request: Request,
        files: Annotated[list[UploadFile], File(description="The scan, as for /predict/ct")],
    ) -> PredictionResponse:
        model = _served(request, "ct")
        uploads = [(f.file, f.filename) for f in files]
        pred = _ct_call(lambda: model.predict_upload(uploads))
        return PredictionResponse(**_fields(request, model, pred))

    return app


app = create_app()
