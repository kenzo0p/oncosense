"""Request and response models of the API (``/openapi.json`` describes every answer).

Every response carries ``disclaimer`` (not for clinical use) and ``notice``
(``serving.notice``, e.g. that the served models are the synthetic demo).
"""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator, model_validator

from lungrisk.explain.wording import GRAD_CAM_INTERPRETATION
from lungrisk.serving.common import DISCLAIMER

# A pseudonymous patient code: letters, digits, "-" and "_", no spaces, so a full name
# ("Jane Doe") is refused. Store study codes only, never names or record numbers.
PATIENT_CODE = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$"
CODE_RULE = "must be a pseudonymous code: 1 to 32 letters, digits, - or _ (no spaces, never a name)"
JOB_ID = r"^[0-9a-f]{32}$"
SHAP_UNIT = "SHAP value, log-odds"

RiskBand = Literal["low", "intermediate", "high"]
Plane = Literal["axial", "coronal", "sagittal"]
JobStatus = Literal["queued", "running", "done", "failed"]
Sex = Literal["female", "male"]


def _feature_value(value: Any) -> Any:
    """A clinical value: a number, text or null (unknown), with one clear message."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, int | float) and not isinstance(value, bool):
        return value
    raise ValueError(f"must be a number, text or null, not {type(value).__name__}")


FeatureValue = Annotated[Any, BeforeValidator(_feature_value)]
Coordinate = Annotated[float, Field(strict=True, allow_inf_nan=False)]


def readable_errors(errors: list[dict[str, Any]]) -> list[str]:
    """``field.path: message`` for each validation error (no request values)."""
    out = []
    for err in errors:
        loc = [str(x) for x in err.get("loc", ()) if x not in ("body", "query", "form", "path")]
        msg = str(err.get("msg", "invalid")).removeprefix("Value error, ")
        out.append(f"{'.'.join(loc)}: {msg}" if loc else msg)
    return out


class Envelope(BaseModel):
    notice: str | None = None  # serving.notice, e.g. that the models are a synthetic demo
    disclaimer: str = DISCLAIMER


# --- patients ------------------------------------------------------------------------


class PatientRef(BaseModel):
    """An existing patient by ``id``, or one by ``code`` (created if new). ``age`` and
    ``sex``, when given, are stored with the patient."""

    model_config = ConfigDict(extra="forbid")
    id: int | None = Field(None, ge=1)
    code: str | None = Field(
        None,
        description="Pseudonymous study code; never a name",
        json_schema_extra={"pattern": PATIENT_CODE},
    )
    age: int | None = Field(None, ge=0, le=130)  # a plausibility check, not a clinical limit
    sex: Sex | None = None

    @field_validator("code")
    @classmethod
    def _pseudonymous(cls, code: str | None) -> str | None:
        if code is not None and not re.fullmatch(PATIENT_CODE, code):
            raise ValueError(CODE_RULE)
        return code

    @model_validator(mode="after")
    def _one_of_id_or_code(self) -> PatientRef:
        if (self.id is None) == (self.code is None):
            raise ValueError("Give the patient's id or code (one of them)")
        return self


class PatientOut(BaseModel):
    id: int
    code: str
    age: int | None
    sex: str | None
    created_at: datetime


class PatientSummary(PatientOut):
    n_assessments: int
    last_assessment_at: datetime | None
    last_risk: float | None
    last_risk_band: RiskBand | None


class Page(Envelope):
    total: int
    limit: int
    offset: int


class PatientsPage(Page):
    items: list[PatientSummary]


# --- assessments ---------------------------------------------------------------------


class ClinicalAssessmentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    patient: PatientRef
    # Raw input columns of the served clinical run (GET /models: clinical.inputs and,
    # for PLCOm2012, reference_inputs); null = unknown (imputed as in training).
    features: dict[str, FeatureValue]
    # A finished CT job of the same patient: its CT score is stored with the assessment
    # and, when the fusion model is served for that CT model, combined with the clinical
    # risk into fused_risk.
    ct_job_id: str | None = Field(None, pattern=JOB_ID)


class ShapValue(BaseModel):
    feature: str
    value: str  # the patient's value, as shown
    shap: float  # log-odds
    direction: Literal["higher", "lower", "none"]
    text: str  # "<feature> = <value>: associated with higher predicted risk"


class AssessmentOut(BaseModel):
    id: int
    patient_id: int
    patient_code: str
    created_at: datetime
    inputs: dict[str, Any]
    clinical_risk: float
    plco_risk: float | None
    ct_score: float | None
    fused_risk: float | None
    risk: float  # fused_risk if there is one, else clinical_risk: the risk that is banded
    risk_band: RiskBand | None
    model_version: str


class AssessmentsPage(Page):
    items: list[AssessmentOut]


class RiskBandCutoffs(BaseModel):
    low_below: float
    high_from: float
    source: str


class ClinicalAssessmentResponse(Envelope):
    assessment: AssessmentOut
    risk_basis: Literal["fused_risk", "clinical_risk"]
    risk_band_note: str | None  # why risk_band is null
    # The cut-offs risk_band was given with (low below low_below, high from high_from);
    # null when no bands were set, or for an assessment saved before they were stored.
    risk_band_cutoffs: RiskBandCutoffs | None = None
    plco_note: str | None  # why plco_risk is null
    plco_horizon_years: int
    plco_source: str
    top_shap: list[ShapValue]  # the clinical model's largest SHAP values, largest first
    shap_unit: str = SHAP_UNIT
    shap_note: str | None = None  # why top_shap is empty
    interpretation: str | None = None
    runs: dict[str, str]  # stage -> served run used
    warnings: list[str]


class PatientDetail(Envelope):
    patient: PatientOut
    assessments: list[AssessmentOut]  # newest first
    ct_jobs: list[CTJobSummary]  # newest first


# --- CT jobs -------------------------------------------------------------------------


class NoduleCandidate(BaseModel):
    """A nodule to score: its centre in world coordinates (mm, as in the LUNA16 / LUNA25
    annotations) and, if measured by the reader, its diameter (stored, not computed)."""

    model_config = ConfigDict(extra="forbid")
    x: Coordinate
    y: Coordinate
    z: Coordinate
    diameter_mm: float | None = Field(None, gt=0, allow_inf_nan=False)


class NoduleOut(BaseModel):
    id: int
    x: float
    y: float
    z: float
    diameter_mm: float | None  # as given with the upload; the API does not measure nodules
    malignancy_prob: float


class CTJobSummary(BaseModel):
    job_id: str
    status: JobStatus
    progress: float
    created_at: datetime
    stage: str | None
    patient_ct_score: float | None


class CTJobResponse(Envelope):
    job_id: str
    patient_id: int
    patient_code: str
    status: JobStatus
    progress: float  # 0 to 1
    error: str | None
    created_at: datetime
    updated_at: datetime
    stage: str | None  # ctnodule (nodule model) or ct (whole-scan model)
    run: str | None
    nodules: list[NoduleOut] | None  # when done (empty for the whole-scan model)
    patient_ct_score: float | None  # when done
    patient_score_rule: str | None
    slices_available: bool
    status_url: str


class SlicesResponse(Envelope):
    job_id: str
    nodule: int
    plane: Plane
    n_slices: int
    centre_index: int  # the slice through the nodule centre
    width: int  # pixels, after scale
    height: int
    scale: int
    voxel_mm: float | None  # patch voxel size
    slices: list[str]  # base64 PNG, grey, one per slice
    heatmaps: list[str]  # base64 PNG, RGBA, same size as the slices
    heatmap_encoding: str = (
        "RGBA PNG: colour from the inferno map, alpha = Grad-CAM (scaled to max 1); draw "
        "it over the slice of the same index"
    )
    orientation: str = "first array row at the bottom, as in the API's Grad-CAM figures"
    interpretation: str = GRAD_CAM_INTERPRETATION


# --- stats and metrics ---------------------------------------------------------------


class RiskBandCounts(BaseModel):
    low: int = 0
    intermediate: int = 0
    high: int = 0
    unbanded: int = 0  # assessed while no risk bands were set


class WeekCount(BaseModel):
    week_start: date  # Monday (UTC)
    count: int


class JobCounts(BaseModel):
    queued: int = 0
    running: int = 0
    done: int = 0
    failed: int = 0


class StatsResponse(Envelope):
    n_patients: int
    n_assessments: int
    risk_band_counts: RiskBandCounts
    risk_band_cutoffs: RiskBandCutoffs | None  # null: not set (see risk_band_note)
    risk_band_note: str | None
    assessments_per_week: list[WeekCount]  # oldest first, weeks without any included
    mean_risk: float | None
    mean_clinical_risk: float | None
    mean_fused_risk: float | None
    ct_jobs: JobCounts


class RocPoint(BaseModel):
    fpr: float
    tpr: float


class CalibrationPoint(BaseModel):
    mean_predicted: float
    observed: float  # fraction of positives in the bin
    count: int


class StageMetrics(BaseModel):
    stage: str
    stage_number: int
    label: str
    available: bool
    reason: str | None = None  # why the stage has no metrics here
    run: str | None = None
    split: str = "test"  # the held-out test patients of the shared split
    unit: str = "patient"
    auc: float | None = None
    auc_ci_low: float | None = None
    auc_ci_high: float | None = None
    ci_level: float | None = None
    n_bootstrap: int | None = None
    brier: float | None = None
    n: int | None = None
    n_positive: int | None = None
    roc: list[RocPoint] = []
    calibration: list[CalibrationPoint] = []
    calibration_bins: int | None = None
    auc_difference: dict[str, dict[str, Any]] | None = None  # fusion minus each stage
    # From synthetic data (the synthetic cohort or demo): a pipeline test, not a result.
    pipeline_test: bool = False
    pipeline_test_reason: str | None = None


class ModelMetricsResponse(Envelope):
    stages: list[StageMetrics]


# --- service -------------------------------------------------------------------------


class StageStatusOut(BaseModel):
    available: bool
    run: str | None
    reason: str | None


class HealthResponse(Envelope):
    status: Literal["ok"]
    version: str
    models: dict[str, StageStatusOut]


class ModelsResponse(Envelope):
    models: dict[str, dict[str, Any]]  # stage -> the served run's description


PatientDetail.model_rebuild()
