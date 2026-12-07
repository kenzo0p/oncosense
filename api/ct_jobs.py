"""CT jobs: an uploaded scan scored in the background, with progress in the database.

``POST /api/ct/upload`` saves the upload to a new temporary folder (refusing bad files at
once), records a ``queued`` job and schedules :func:`run_ct_job`. That runs in a thread
of the API process and calls the CT worker process (torch never loads here): the nodule
model when nodule centres were given, else the whole-scan model. The uploaded scan is
deleted when the job ends, whatever the outcome. Each nodule's patch and Grad-CAM map
(per patient) are kept in the CT jobs folder for ``/slices``; nothing about the upload
is logged.
"""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy.engine import Engine
from sqlmodel import Session

from api.db import CTJob, utcnow
from lungrisk.common.log import get_logger
from lungrisk.serving.common import NODULE_STAGE

logger = get_logger(__name__)

QUEUED_PROGRESS = 0.0
STARTED_PROGRESS = 0.05
MODEL_SHARE = 0.9  # progress between STARTED_PROGRESS and done comes from the worker
WHOLE_SCAN_RULE = "whole-scan model probability"
FAILED = "The CT model failed on this scan"


def update_job(engine: Engine, job_id: str, **fields: Any) -> None:
    with Session(engine) as session:
        job = session.get(CTJob, job_id)
        if job is None:  # removed meanwhile
            return
        for key, value in fields.items():
            setattr(job, key, value)
        job.updated_at = utcnow()
        session.add(job)
        session.commit()


def nodule_file(jobs_dir: Path, job_id: str, nodule_id: int) -> Path:
    """Where a job keeps one nodule's patch and Grad-CAM map (``job_id`` is a uuid hex)."""
    return Path(jobs_dir) / job_id / f"nodule_{int(nodule_id)}.npz"


def save_nodule_arrays(path: Path, patch: np.ndarray, cam: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, patch=np.asarray(patch), cam=np.asarray(cam))


def load_nodule_arrays(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return data["patch"].astype(np.float32), data["cam"].astype(np.float32)


def nodules_result(
    candidates: Sequence[Any], probabilities: Sequence[float]
) -> list[dict[str, Any]]:
    """``[{id, x, y, z, diameter_mm, malignancy_prob}]``: the candidates (as uploaded) with
    their scores, numbered from 1 in upload order."""
    if len(candidates) != len(probabilities):
        raise ValueError("One probability per nodule is needed")
    return [
        {
            "id": i + 1,
            "x": float(c.x),
            "y": float(c.y),
            "z": float(c.z),
            "diameter_mm": None if c.diameter_mm is None else float(c.diameter_mm),
            "malignancy_prob": float(p),
        }
        for i, (c, p) in enumerate(zip(candidates, probabilities, strict=True))
    ]


def run_ct_job(
    engine: Engine,
    models: Any,
    jobs_dir: Path,
    job_id: str,
    stage: str,
    scan_path: Path,
    scan_dir: Path,
    candidates: Sequence[Any] | None,
) -> None:
    """Score the saved scan with the ``stage`` model and record the outcome (never raises)."""
    from lungrisk.serving.ct_service import UploadError, WorkerError  # no torch

    last = [STARTED_PROGRESS]

    def on_progress(fraction: float) -> None:
        value = round(STARTED_PROGRESS + MODEL_SHARE * min(max(fraction, 0.0), 1.0), 4)
        if value > last[0]:  # progress only moves forward
            last[0] = value
            update_job(engine, job_id, progress=value)

    try:
        update_job(engine, job_id, status="running", progress=STARTED_PROGRESS)
        model = models.get(stage)
        if model is None:
            raise RuntimeError(f"The {stage} model is no longer served")
        if stage == NODULE_STAGE:
            centres = [[c.x, c.y, c.z] for c in candidates or []]
            out = model.analyse_path(scan_path, centres, on_progress=on_progress)
            for i, nodule in enumerate(out["nodules"]):
                save_nodule_arrays(
                    nodule_file(jobs_dir, job_id, i + 1), nodule["patch"], nodule["cam"]
                )
            result = {
                "stage": stage,
                "run": model.run.name,
                "nodules": nodules_result(
                    candidates or [], [n["probability"] for n in out["nodules"]]
                ),
                "patient_ct_score": float(out["probability"]),
                "patient_score_rule": out["patient_score"],
                "target_layer": getattr(model, "target_layer", None),
                "feature_map_grid": out.get("feature_map_grid"),
                "voxel_mm": (getattr(model, "patch_settings", None) or {}).get("spacing_mm"),
                "slices_available": True,
            }
        else:
            out = model.analyse_path(scan_path, on_progress=on_progress)
            result = {
                "stage": stage,
                "run": model.run.name,
                "nodules": [],
                "patient_ct_score": float(out["probability"]),
                "patient_score_rule": WHOLE_SCAN_RULE,
                "slices_available": False,
            }
        update_job(engine, job_id, status="done", progress=1.0, result=result, error=None)
    except UploadError as exc:
        update_job(engine, job_id, status="failed", error=str(exc))
    except WorkerError as exc:
        if exc.kind != "scan":
            logger.error("CT job worker error: %s", exc)
        update_job(
            engine, job_id, status="failed", error=str(exc) if exc.kind == "scan" else FAILED
        )
    except TimeoutError as exc:
        update_job(engine, job_id, status="failed", error=str(exc))
    except Exception as exc:  # recorded on the job; the API keeps serving
        logger.error("CT job failed: %s", type(exc).__name__)
        try:
            update_job(engine, job_id, status="failed", error=FAILED)
        except Exception as db_exc:
            logger.error("Could not record the failed CT job: %s", type(db_exc).__name__)
    finally:
        shutil.rmtree(scan_dir, ignore_errors=True)
