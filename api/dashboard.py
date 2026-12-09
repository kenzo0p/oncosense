"""``/api``: the endpoints of the dashboard (a separate Next.js app; CORS in ``api.main``).

* ``POST /api/predict/clinical``: clinical risk, PLCOm2012 risk, risk band, the top 8
  SHAP values, saved as an assessment of a patient (optionally with a finished CT job:
  its CT score and the fused risk).
* ``POST /api/ct/upload``: a scan (``.mhd`` + ``.raw``, a ``.zip`` of one DICOM series, or
  one ``.nii`` / ``.nii.gz`` / ``.nrrd`` / ``.mha``) -> a CT job, scored in the background.
  With ``nodules`` (centres in world mm; the project has no nodule detector) the nodule
  model scores each one; without, the whole-scan model scores the scan.
* ``GET /api/ct/jobs/{id}``: status and progress; when done, the nodules and the CT score.
* ``GET /api/ct/jobs/{id}/slices``: a nodule's patch slices and Grad-CAM heatmaps (PNG).
* ``GET /api/patients``, ``/api/patients/{id}``, ``/api/assessments``, ``/api/stats``.
* ``GET /api/assessments/{id}``: one assessment as ``POST /api/predict/clinical``
  answered it (its notes, SHAP values and band cut-offs are stored with it).
* ``GET /api/model/metrics``: each served run's saved test AUC (95% CI), Brier score,
  ROC and calibration points.

Assessments are stored in the API's database (``api.db``). Risk bands use
``serving.risk_bands``, which stays null (band null, with a note) until cut-offs with a
cited source are set. Research prototype. Not a medical device; not for clinical use.
"""

from __future__ import annotations

import base64
import math
import shutil
import tempfile
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, BackgroundTasks, File, Form, Query, Request, UploadFile
from fastapi import Path as PathParam
from fastapi.exceptions import RequestValidationError
from pydantic import TypeAdapter, ValidationError
from sqlalchemy import case
from sqlalchemy.engine import Engine
from sqlalchemy.orm import aliased
from sqlmodel import Session, col, func, select

from api.ct_jobs import load_nodule_arrays, nodule_file, run_ct_job
from api.db import Assessment, CTJob, Patient, as_utc, fail_unfinished_jobs, make_engine
from api.errors import APIError, error_responses
from api.schemas import (
    JOB_ID,
    AssessmentOut,
    AssessmentsPage,
    ClinicalAssessmentRequest,
    ClinicalAssessmentResponse,
    CTJobResponse,
    CTJobSummary,
    JobCounts,
    ModelMetricsResponse,
    NoduleCandidate,
    NoduleOut,
    PatientDetail,
    PatientOut,
    PatientRef,
    PatientsPage,
    PatientSummary,
    Plane,
    RiskBandCounts,
    RiskBandCutoffs,
    ShapValue,
    SlicesResponse,
    StageMetrics,
    StatsResponse,
    WeekCount,
)
from api.settings import Settings
from lungrisk.clinical.plco import HORIZON_YEARS, SOURCE
from lungrisk.common.config import ConfigError
from lungrisk.common.log import get_logger
from lungrisk.explain.runs import explanations_dir
from lungrisk.serving.common import NODULE_STAGE, STAGES
from lungrisk.serving.model_metrics import STAGE_LABEL, STAGE_NUMBER, stage_metrics
from lungrisk.serving.risk_bands import RiskBands, load_risk_bands

logger = get_logger(__name__)

PREFIX = "/api"
CT_UPLOAD_PATH = f"{PREFIX}/ct/upload"
DB_NAME = "lungrisk.db"
JOBS_SUBDIR = "api_ct_jobs"
TOP_SHAP = 8
MAX_PAGE = 500
NOT_STORED = "Not stored: this assessment was saved before the API kept its explanation"
CANDIDATES_HELP = (
    "JSON list of nodules: centres in world coordinates (mm) and optionally the diameter "
    'measured by the reader, e.g. [{"x": -80.5, "y": 42.0, "z": -150.25, "diameter_mm": 8}]. '
    "Leave out to score the whole scan with the whole-scan model."
)
_CANDIDATES = TypeAdapter(list[NoduleCandidate])

# The (rows, columns) axes of a (z, y, x) patch's slices in each plane (serving.slices).
SLICE_AXES = {"axial": (1, 2), "coronal": (0, 2), "sagittal": (0, 1)}

JobId = Annotated[str, PathParam(pattern=JOB_ID, description="CT job id (32 hex digits)")]


# --- state ---------------------------------------------------------------------------


@dataclass
class DashboardState:
    engine: Engine
    jobs_dir: Path
    risk_bands: RiskBands | None
    risk_bands_note: str | None
    scratch: tempfile.TemporaryDirectory | None = None  # fallback folder (no paths set)
    metrics: list[dict[str, Any]] | None = field(default=None, repr=False)

    def close(self) -> None:
        self.engine.dispose()
        if self.scratch is not None:
            self.scratch.cleanup()


def _inside(path: Path, folder: str | Path) -> bool:
    return path.resolve().is_relative_to(Path(folder).resolve())


def setup_dashboard(cfg: dict[str, Any], settings: Settings) -> DashboardState:
    """Open the database and the CT jobs folder; read the risk bands (see module doc).

    Without ``paths.api_dir`` (or ``LUNGRISK_DATABASE_URL``) and ``paths.explanations_dir``
    (or ``LUNGRISK_CT_JOBS_DIR``) they go to a temporary folder removed at shutdown.
    Neither may be under ``paths.reports_dir``: they hold per-patient data.
    """
    paths = cfg.get("paths") or {}
    bands, note = load_risk_bands(cfg.get("serving") or {})
    scratch = None

    def fallback() -> Path:
        nonlocal scratch
        if scratch is None:
            scratch = tempfile.TemporaryDirectory(prefix="lungrisk-api-")
            logger.warning("paths.api_dir / explanations_dir not set: API data is temporary")
        return Path(scratch.name)

    url = settings.database_url
    if not url:
        folder = Path(paths["api_dir"]) if paths.get("api_dir") else fallback()
        url = f"sqlite:///{folder / DB_NAME}"
    jobs_dir = settings.ct_jobs_dir
    if jobs_dir is None:
        try:
            jobs_dir = explanations_dir(cfg) / JOBS_SUBDIR
        except ConfigError:
            jobs_dir = fallback() / JOBS_SUBDIR
    reports = paths.get("reports_dir", "reports")
    database = url.removeprefix("sqlite:///") if url.startswith("sqlite:///") else None
    for name, path in (("CT jobs folder", jobs_dir), ("database", database)):
        if path is not None and _inside(Path(path), reports):
            raise ConfigError(f"The API's {name} holds per-patient data: not under {reports}")
    jobs_dir = Path(jobs_dir)
    jobs_dir.mkdir(parents=True, exist_ok=True)
    engine = make_engine(url)
    stale = fail_unfinished_jobs(engine)
    if stale:
        logger.warning("Marked %d unfinished CT job(s) of an earlier run as failed", stale)
    return DashboardState(engine, jobs_dir, bands, note, scratch)


def _state(request: Request) -> DashboardState:
    return request.app.state.dashboard


def _notice(request: Request) -> str | None:
    return getattr(request.app.state, "notice", None)


def _served(request: Request, stage: str) -> Any:
    models = request.app.state.models
    model = models.get(stage)
    if model is None:
        status = models.status.get(stage)
        reason = status.reason if status is not None else "not configured"
        raise APIError(503, f"The {stage} model is not available: {reason}")
    return model


def _model_call(fn: Callable[[], Any]) -> Any:
    try:
        return fn()
    except ValueError as exc:  # input the model cannot take
        raise APIError(422, str(exc)) from exc


# --- conversions ---------------------------------------------------------------------


def _risk(a: Assessment) -> float:
    return a.fused_risk if a.fused_risk is not None else a.clinical_risk


def assessment_out(a: Assessment, code: str) -> AssessmentOut:
    return AssessmentOut(
        id=a.id,
        patient_id=a.patient_id,
        patient_code=code,
        created_at=as_utc(a.created_at),
        inputs=a.inputs,
        clinical_risk=a.clinical_risk,
        plco_risk=a.plco_risk,
        ct_score=a.ct_score,
        fused_risk=a.fused_risk,
        risk=_risk(a),
        risk_band=a.risk_band,
        model_version=a.model_version,
    )


def runs_of(model_version: str) -> dict[str, str]:
    """``stage -> run`` from an assessment's ``model_version`` (``"clinical=a; fusion=b"``)."""
    pairs = (part.split("=", 1) for part in model_version.split("; ") if "=" in part)
    return {stage.strip(): run.strip() for stage, run in pairs}


def assessment_response(request: Request, a: Assessment, code: str) -> ClinicalAssessmentResponse:
    """An assessment as ``POST /api/predict/clinical`` answered it (its stored
    ``details``); for one saved before details were stored, what its record holds, with
    notes saying the rest was not stored."""
    details = a.details
    if details is None:
        details = {
            "risk_basis": "fused_risk" if a.fused_risk is not None else "clinical_risk",
            "risk_band_note": None if a.risk_band is not None else NOT_STORED,
            "plco_note": None if a.plco_risk is not None else NOT_STORED,
            "plco_horizon_years": HORIZON_YEARS,
            "plco_source": SOURCE,
            "top_shap": [],
            "shap_note": NOT_STORED,
            "runs": runs_of(a.model_version),
            "warnings": [],
        }
    return ClinicalAssessmentResponse(
        assessment=assessment_out(a, code), **details, notice=_notice(request)
    )


def patient_out(p: Patient) -> PatientOut:
    return PatientOut(id=p.id, code=p.code, age=p.age, sex=p.sex, created_at=as_utc(p.created_at))


def job_out(request: Request, job: CTJob, code: str) -> CTJobResponse:
    r = job.result or {}
    return CTJobResponse(
        job_id=job.id,
        patient_id=job.patient_id,
        patient_code=code,
        status=job.status,
        progress=job.progress,
        error=job.error,
        created_at=as_utc(job.created_at),
        updated_at=as_utc(job.updated_at),
        stage=r.get("stage"),
        run=r.get("run"),
        nodules=[NoduleOut(**n) for n in r["nodules"]] if job.status == "done" else None,
        patient_ct_score=r.get("patient_ct_score"),
        patient_score_rule=r.get("patient_score_rule"),
        slices_available=bool(r.get("slices_available")),
        status_url=f"{PREFIX}/ct/jobs/{job.id}",
        notice=_notice(request),
    )


def job_summary(job: CTJob) -> CTJobSummary:
    r = job.result or {}
    return CTJobSummary(
        job_id=job.id,
        status=job.status,
        progress=job.progress,
        created_at=as_utc(job.created_at),
        stage=r.get("stage"),
        patient_ct_score=r.get("patient_ct_score"),
    )


def patient_details_from_features(ref: PatientRef, features: dict[str, Any]) -> PatientRef:
    """``ref`` with ``age`` / ``sex`` taken from the clinical inputs when it has none
    (an ``age`` number, a ``sex`` of female / male). ``ref`` is not modified."""
    update: dict[str, Any] = {}
    age = features.get("age")
    if (
        ref.age is None
        and isinstance(age, int | float)
        and not isinstance(age, bool)
        and math.isfinite(age)
        and float(age).is_integer()
        and 0 <= age <= 130
    ):
        update["age"] = int(age)
    sex = features.get("sex")
    if ref.sex is None and isinstance(sex, str) and sex.strip().lower() in ("female", "male"):
        update["sex"] = sex.strip().lower()
    return ref.model_copy(update=update)


def resolve_patient(session: Session, ref: PatientRef) -> Patient:
    """The patient ``ref`` names (404 for an unknown id; a new code creates one), with
    the age and sex it gives stored. Flushed, not committed."""
    if ref.id is not None:
        patient = session.get(Patient, ref.id)
        if patient is None:
            raise APIError(404, f"No patient with id {ref.id}", "patient_not_found")
    else:
        patient = session.exec(select(Patient).where(Patient.code == ref.code)).first()
        if patient is None:
            patient = Patient(code=ref.code)
    if ref.age is not None:
        patient.age = ref.age
    if ref.sex is not None:
        patient.sex = ref.sex
    session.add(patient)
    session.flush()
    return patient


def _invalid(field_name: str, exc: ValidationError) -> RequestValidationError:
    return RequestValidationError(
        [
            {"type": e["type"], "loc": ("body", field_name, *e["loc"]), "msg": e["msg"]}
            for e in exc.errors(include_url=False, include_input=False)
        ]
    )


def parse_candidates(text: str) -> list[NoduleCandidate]:
    """The ``nodules`` form field; 422 with each error's path."""
    try:
        candidates = _CANDIDATES.validate_json(text)
    except ValidationError as exc:
        raise _invalid("nodules", exc) from exc
    if not candidates:
        raise RequestValidationError(
            [
                {
                    "type": "too_short",
                    "loc": ("body", "nodules"),
                    "msg": "Give at least one nodule, or leave the field out",
                }
            ]
        )
    return candidates


def _b64(png: bytes) -> str:
    return base64.b64encode(png).decode("ascii")


# --- routes --------------------------------------------------------------------------

router = APIRouter(prefix=PREFIX, tags=["dashboard"])


@router.post(
    "/predict/clinical",
    responses=error_responses(404, 409, 422, 503),
    summary="Clinical risk of a patient, saved as an assessment",
)
def predict_clinical(
    request: Request, body: ClinicalAssessmentRequest
) -> ClinicalAssessmentResponse:
    state = _state(request)
    model = _served(request, "clinical")
    for name, value in body.features.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise APIError(422, f"'{name}' must be a finite number or null")
    job_result = None
    if body.ct_job_id is not None:
        with Session(state.engine) as session:
            job = session.get(CTJob, body.ct_job_id)
            if job is None:
                raise APIError(404, "No CT job with that id", "ct_job_not_found")
            if job.status != "done":
                raise APIError(409, f"The CT job is {job.status}, not done", "ct_job_not_done")
            job_result, job_patient = job.result, job.patient_id

    pred = _model_call(
        lambda: model.predict(body.features, explain=True, top_k=TOP_SHAP, figure=False)
    )
    clinical = float(pred.probability)
    plco = pred.details["plcom2012"]
    runs = {"clinical": model.run.name}
    warnings = list(pred.warnings)
    ct_score = fused = None
    if job_result is not None:
        stage, ct_score = job_result["stage"], float(job_result["patient_ct_score"])
        runs[stage] = job_result["run"]
        fused, why_not = _fuse(request, model.run.name, clinical, stage, ct_score, runs[stage])
        if why_not:
            warnings.append(why_not)
        else:
            runs["fusion"] = request.app.state.models.get("fusion").run.name
    risk = fused if fused is not None else clinical
    band = state.risk_bands.band(risk) if state.risk_bands is not None else None
    factors = pred.details.get("top_factors")
    details = {
        "risk_basis": "fused_risk" if fused is not None else "clinical_risk",
        "risk_band_note": None if band is not None else state.risk_bands_note,
        "risk_band_cutoffs": state.risk_bands.to_dict() if state.risk_bands is not None else None,
        "plco_note": plco.get("note"),
        "plco_horizon_years": plco["horizon_years"],
        "plco_source": plco["source"],
        "top_shap": [ShapValue(**f).model_dump() for f in factors or []],
        "shap_note": None
        if factors is not None
        else "No SHAP values: explanations are off for the served clinical run "
        "(serving.explain, or its training table is not available)",
        "interpretation": pred.details.get("interpretation"),
        "runs": runs,
        "warnings": warnings,
    }

    with Session(state.engine) as session:
        ref = patient_details_from_features(body.patient, body.features)
        patient = resolve_patient(session, ref)
        if job_result is not None and job_patient != patient.id:
            raise APIError(409, "The CT job belongs to another patient", "ct_job_other_patient")
        assessment = Assessment(
            patient_id=patient.id,
            inputs={"features": body.features, "ct_job_id": body.ct_job_id},
            clinical_risk=clinical,
            plco_risk=plco.get("probability"),
            ct_score=ct_score,
            fused_risk=fused,
            risk_band=band,
            model_version="; ".join(f"{s}={r}" for s, r in runs.items()),
            details=details,
        )
        session.add(assessment)
        session.commit()
        session.refresh(assessment)
        return assessment_response(request, assessment, patient.code)


def _fuse(
    request: Request, clinical_run: str, clinical: float, stage: str, ct_score: float, ct_run: str
) -> tuple[float | None, str | None]:
    """The fused risk, or ``(None, why not)``: fusion is only meaningful for the exact
    clinical and CT runs it was trained on."""
    models = request.app.state.models
    fusion = models.get("fusion")
    if fusion is None:
        status = models.status.get("fusion")
        reason = status.reason if status is not None else "not configured"
        return None, f"No fused risk: the fusion model is not served ({reason})"
    inputs = fusion.input_runs
    if set(inputs) != {"clinical", stage}:
        return None, (
            f"No fused risk: the served fusion run combines {sorted(inputs)}, "
            f"not clinical and {stage}"
        )
    for name, run in (("clinical", clinical_run), (stage, ct_run)):
        if inputs[name] != run:
            return None, (
                f"No fused risk: the fusion run was trained on {name} run {inputs[name]!r}, "
                f"this score comes from {run!r}"
            )
    pred = _model_call(
        lambda: fusion.predict({"clinical": clinical, stage: ct_score}, explain=False)
    )
    return float(pred.probability), None


@router.post(
    "/ct/upload",
    status_code=202,
    responses=error_responses(404, 413, 415, 422, 503),
    summary="Upload a scan; it is scored in the background (a CT job)",
)
def ct_upload(
    request: Request,
    background: BackgroundTasks,
    files: Annotated[
        list[UploadFile],
        File(
            description="The scan: a .mhd with its .raw, a .zip of one DICOM series, "
            "or one .nii / .nii.gz / .nrrd / .mha file"
        ),
    ],
    nodules: Annotated[str | None, Form(description=CANDIDATES_HELP)] = None,
    patient_id: Annotated[int | None, Form(description="An existing patient's id")] = None,
    patient_code: Annotated[
        str | None, Form(description="A patient's pseudonymous code (created if new)")
    ] = None,
) -> CTJobResponse:
    from lungrisk.serving.ct_service import UploadError, save_uploads, upload_suffix  # no torch

    state = _state(request)
    try:
        ref = PatientRef(id=patient_id, code=patient_code)
    except ValidationError as exc:
        raise _invalid("patient", exc) from exc
    candidates = parse_candidates(nodules) if nodules is not None else None
    stage = NODULE_STAGE if candidates is not None else "ct"
    model = _served(request, stage)
    if candidates is not None and len(candidates) > model.max_nodules:
        raise APIError(422, f"Give 1 to {model.max_nodules} nodules")

    uploads = [(f.file, f.filename) for f in files]
    scan_dir = Path(tempfile.mkdtemp(prefix="lungrisk-ctjob-"))
    try:
        if len(uploads) == 1:
            upload_suffix(uploads[0][1])  # refuse a wrong type before copying anything
        scan_path = save_uploads(uploads, scan_dir, max_bytes=model.max_upload_bytes)
        with Session(state.engine) as session:
            patient = resolve_patient(session, ref)
            # The stage is known now: the dashboard's progress steps depend on it.
            job = CTJob(
                id=uuid.uuid4().hex,
                patient_id=patient.id,
                status="queued",
                result={"stage": stage},
            )
            session.add(job)
            session.commit()
            session.refresh(job)
            out = job_out(request, job, patient.code)
    except UploadError as exc:
        shutil.rmtree(scan_dir, ignore_errors=True)
        raise APIError(exc.status, str(exc)) from exc
    except BaseException:
        shutil.rmtree(scan_dir, ignore_errors=True)
        raise
    background.add_task(
        run_ct_job,
        state.engine,
        request.app.state.models,
        state.jobs_dir,
        out.job_id,
        stage,
        scan_path,
        scan_dir,
        candidates,
    )
    return out


def _job(session: Session, job_id: str) -> CTJob:
    job = session.get(CTJob, job_id)
    if job is None:
        raise APIError(404, "No CT job with that id", "ct_job_not_found")
    return job


@router.get("/ct/jobs/{job_id}", responses=error_responses(404, 422), summary="A CT job")
def ct_job(request: Request, job_id: JobId) -> CTJobResponse:
    with Session(_state(request).engine) as session:
        job = _job(session, job_id)
        return job_out(request, job, session.get(Patient, job.patient_id).code)


@router.get(
    "/ct/jobs/{job_id}/slices",
    responses=error_responses(404, 409, 422),
    summary="A nodule's patch slices and Grad-CAM heatmaps",
)
def ct_job_slices(
    request: Request,
    job_id: JobId,
    nodule: Annotated[int, Query(ge=1, description="Nodule id (from the job's nodules)")],
    plane: Annotated[Plane, Query()] = "axial",
    scale: Annotated[int, Query(ge=1, le=8, description="Pixels per voxel side")] = 4,
) -> SlicesResponse:
    from lungrisk.serving.slices import slice_pngs

    state = _state(request)
    with Session(state.engine) as session:
        job = _job(session, job_id)
    if job.status != "done":
        raise APIError(409, f"The CT job is {job.status}, not done", "ct_job_not_done")
    result = job.result or {}
    if not result.get("slices_available"):
        raise APIError(404, "This job used the whole-scan model: no nodule patches", "no_slices")
    if nodule not in [n["id"] for n in result["nodules"]]:
        raise APIError(404, f"The CT job has no nodule {nodule}", "nodule_not_found")
    path = nodule_file(state.jobs_dir, job.id, nodule)
    if not path.is_file():
        raise APIError(404, "The nodule's patch is no longer kept", "slices_not_found")
    patch, cam = load_nodule_arrays(path)
    slices, heatmaps = slice_pngs(patch, cam, plane, scale=scale)
    n_slices = len(slices)
    rows, cols = (patch.shape[i] for i in SLICE_AXES[plane])
    return SlicesResponse(
        job_id=job.id,
        nodule=nodule,
        plane=plane,
        n_slices=n_slices,
        centre_index=n_slices // 2,
        width=cols * scale,
        height=rows * scale,
        scale=scale,
        voxel_mm=result.get("voxel_mm"),
        slices=[_b64(s) for s in slices],
        heatmaps=[_b64(h) for h in heatmaps],
        notice=_notice(request),
    )


PatientSort = Literal["added", "code", "age", "sex", "last_assessment", "last_risk", "risk_band"]
BAND_ORDER = {"low": 1, "intermediate": 2, "high": 3}


@router.get(
    "/patients",
    responses=error_responses(422),
    summary="Patients: searched by code, sorted (newest first by default), a page at a time",
)
def patients(
    request: Request,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    q: Annotated[
        str | None,
        Query(max_length=64, description="Only codes containing this text (case ignored)"),
    ] = None,
    sort: Annotated[
        PatientSort,
        Query(description="added, code, age, sex, or the latest assessment's date, risk or band"),
    ] = "added",
    order: Annotated[Literal["asc", "desc"], Query()] = "desc",
) -> PatientsPage:
    # Each patient with their latest assessment (by id) and their number of assessments.
    per_patient = (
        select(
            col(Assessment.patient_id).label("patient_id"),
            func.max(Assessment.id).label("latest_id"),
            func.count().label("n"),
        )
        .group_by(col(Assessment.patient_id))
        .subquery()
    )
    latest = aliased(Assessment)
    risk = func.coalesce(latest.fused_risk, latest.clinical_risk)
    band = case(
        *[(latest.risk_band == name, rank) for name, rank in BAND_ORDER.items()], else_=None
    )
    key = {
        "added": col(Patient.id),
        "code": func.lower(Patient.code),
        "age": col(Patient.age),
        "sex": col(Patient.sex),
        "last_assessment": latest.created_at,
        "last_risk": risk,
        "risk_band": band,
    }[sort]
    where = []
    if q is not None and q.strip():
        where.append(func.lower(Patient.code).contains(q.strip().lower(), autoescape=True))

    with Session(_state(request).engine) as session:
        total = session.exec(select(func.count()).select_from(Patient).where(*where)).one()
        rows = session.exec(
            select(Patient, latest, per_patient.c.n)
            .outerjoin(per_patient, per_patient.c.patient_id == Patient.id)
            .outerjoin(latest, latest.id == per_patient.c.latest_id)
            .where(*where)
            # Missing values last in either order; ties newest first.
            .order_by(key.is_(None), key.asc() if order == "asc" else key.desc())
            .order_by(col(Patient.id).desc())
            .offset(offset)
            .limit(limit)
        ).all()
        items = [
            PatientSummary(
                **patient_out(p).model_dump(),
                n_assessments=n or 0,
                last_assessment_at=as_utc(last.created_at) if last else None,
                last_risk=_risk(last) if last else None,
                last_risk_band=last.risk_band if last else None,
            )
            for p, last, n in rows
        ]
    return PatientsPage(
        items=items, total=total, limit=limit, offset=offset, notice=_notice(request)
    )


@router.get(
    "/patients/{patient_id}",
    responses=error_responses(404, 422),
    summary="A patient with their assessments and CT jobs",
)
def patient_detail(request: Request, patient_id: Annotated[int, PathParam(ge=1)]) -> PatientDetail:
    with Session(_state(request).engine) as session:
        patient = session.get(Patient, patient_id)
        if patient is None:
            raise APIError(404, f"No patient with id {patient_id}", "patient_not_found")
        assessments = session.exec(
            select(Assessment)
            .where(Assessment.patient_id == patient_id)
            .order_by(col(Assessment.id).desc())
        ).all()
        jobs = session.exec(
            select(CTJob)
            .where(CTJob.patient_id == patient_id)
            .order_by(col(CTJob.created_at).desc())
        ).all()
        return PatientDetail(
            patient=patient_out(patient),
            assessments=[assessment_out(a, patient.code) for a in assessments],
            ct_jobs=[job_summary(j) for j in jobs],
            notice=_notice(request),
        )


@router.get("/assessments", responses=error_responses(422), summary="Assessments, newest first")
def assessments(
    request: Request,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    risk_band: Annotated[
        Literal["low", "intermediate", "high", "unbanded"] | None,
        Query(description="Only this band (unbanded: assessed while no bands were set)"),
    ] = None,
    patient_id: Annotated[int | None, Query(ge=1)] = None,
) -> AssessmentsPage:
    query = select(Assessment, Patient.code).join(Patient)
    counter = select(func.count()).select_from(Assessment)
    conditions = []
    if risk_band == "unbanded":
        conditions.append(col(Assessment.risk_band).is_(None))
    elif risk_band is not None:
        conditions.append(Assessment.risk_band == risk_band)
    if patient_id is not None:
        conditions.append(Assessment.patient_id == patient_id)
    for condition in conditions:
        query, counter = query.where(condition), counter.where(condition)
    with Session(_state(request).engine) as session:
        total = session.exec(counter).one()
        rows = session.exec(
            query.order_by(col(Assessment.id).desc()).offset(offset).limit(limit)
        ).all()
        items = [assessment_out(a, code) for a, code in rows]
    return AssessmentsPage(
        items=items, total=total, limit=limit, offset=offset, notice=_notice(request)
    )


@router.get(
    "/assessments/{assessment_id}",
    responses=error_responses(404, 422),
    summary="An assessment as it was made: risks, band, notes and SHAP values",
)
def assessment_detail(
    request: Request, assessment_id: Annotated[int, PathParam(ge=1)]
) -> ClinicalAssessmentResponse:
    with Session(_state(request).engine) as session:
        row = session.exec(
            select(Assessment, Patient.code).join(Patient).where(Assessment.id == assessment_id)
        ).first()
        if row is None:
            raise APIError(404, f"No assessment with id {assessment_id}", "assessment_not_found")
        return assessment_response(request, *row)


def week_start(moment: datetime) -> date:
    """The Monday of ``moment``'s week (UTC)."""
    day = as_utc(moment).date()
    return day - timedelta(days=day.weekday())


def weekly_counts(times: list[datetime], weeks: int, now: datetime) -> list[WeekCount]:
    """Counts per week for the ``weeks`` weeks up to ``now``'s, oldest first, zeros kept."""
    if weeks < 1:
        raise ValueError("weeks must be at least 1")
    last = week_start(now)
    starts = [last - timedelta(weeks=weeks - 1 - i) for i in range(weeks)]
    counts = dict.fromkeys(starts, 0)
    for t in times:
        start = week_start(t)
        if start in counts:
            counts[start] += 1
    return [WeekCount(week_start=s, count=counts[s]) for s in starts]


def _mean(values: list[float]) -> float | None:
    return float(sum(values) / len(values)) if values else None


@router.get("/stats", responses=error_responses(422), summary="Counts and means for the dashboard")
def stats(request: Request, weeks: Annotated[int, Query(ge=1, le=104)] = 12) -> StatsResponse:
    state = _state(request)
    with Session(state.engine) as session:
        n_patients = session.exec(select(func.count()).select_from(Patient)).one()
        rows = session.exec(
            select(
                Assessment.created_at,
                Assessment.clinical_risk,
                Assessment.fused_risk,
                Assessment.risk_band,
            )
        ).all()
        job_rows = session.exec(select(CTJob.status, func.count()).group_by(CTJob.status)).all()
    bands = RiskBandCounts()
    for row in rows:
        name = row[3] or "unbanded"
        setattr(bands, name, getattr(bands, name) + 1)
    cutoffs = state.risk_bands
    return StatsResponse(
        n_patients=n_patients,
        n_assessments=len(rows),
        risk_band_counts=bands,
        risk_band_cutoffs=RiskBandCutoffs(**cutoffs.to_dict()) if cutoffs else None,
        risk_band_note=state.risk_bands_note,
        assessments_per_week=weekly_counts([r[0] for r in rows], weeks, datetime.now(UTC)),
        mean_risk=_mean([r[2] if r[2] is not None else r[1] for r in rows]),
        mean_clinical_risk=_mean([r[1] for r in rows]),
        mean_fused_risk=_mean([r[2] for r in rows if r[2] is not None]),
        ct_jobs=JobCounts(**dict(job_rows)),
        notice=_notice(request),
    )


def served_metrics(models: Any) -> list[dict[str, Any]]:
    """:func:`stage_metrics` of every stage (or why a stage has none)."""
    out = []
    for stage in STAGES:
        base = {"stage": stage, "stage_number": STAGE_NUMBER[stage], "label": STAGE_LABEL[stage]}
        model = models.get(stage)
        if model is None:
            status = models.status.get(stage)
            reason = status.reason if status is not None else "not configured"
            run = status.run if status is not None else None
            out.append({**base, "available": False, "reason": reason, "run": run})
            continue
        try:
            out.append({"available": True, **stage_metrics(model.run, stage)})
        except (FileNotFoundError, ValueError, KeyError) as exc:
            out.append({**base, "available": False, "run": model.run.name, "reason": f"{exc}"})
    return out


@router.get("/model/metrics", summary="Saved test metrics of the served runs")
def model_metrics(request: Request) -> ModelMetricsResponse:
    state = _state(request)
    if state.metrics is None:  # computed once per process: the served runs do not change
        state.metrics = served_metrics(request.app.state.models)
    return ModelMetricsResponse(
        stages=[StageMetrics(**m) for m in state.metrics], notice=_notice(request)
    )
