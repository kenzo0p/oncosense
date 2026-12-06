"""LungRisk REST API.

Run with ``make api`` (uvicorn, http://127.0.0.1:8000/docs).
Research prototype. Not a medical device; not for clinical use.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from lungrisk import __version__

app = FastAPI(
    title="LungRisk API",
    version=__version__,
    description="Lung cancer risk models (research prototype, not for clinical use).",
)


class ClinicalInput(BaseModel):
    age_years: float = Field(ge=0)
    cigarettes_per_day: float = Field(ge=0)
    years_smoked: float = Field(ge=0)


class RiskOutput(BaseModel):
    risk: float = Field(ge=0, le=1)
    model_version: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.post("/predict/clinical", response_model=RiskOutput)
def predict_clinical(payload: ClinicalInput) -> RiskOutput:
    # TODO(stage 1): load the trained clinical model from a path in config (weights are
    # never committed) and return its calibrated probability.
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="No trained clinical model is loaded yet.",
    )
