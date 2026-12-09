"""Saved test-set evaluation of a served run, for ``GET /api/model/metrics``.

AUC with its bootstrap CI and the Brier score are read from the run's ``metrics.json``
(written by ``Run.evaluate_binary``); the ROC and calibration points are computed from
the run's saved test predictions, binned as the run's calibration plot. Everything is an
aggregate over the held-out test patients: no patient IDs, labels or single predictions.

No torch, xgboost or shap. Tests in ``tests/test_api_dashboard.py``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from lungrisk.common.metrics import calibration_points, roc_points
from lungrisk.common.predictions import PROB_COL, SPLIT_COL, TEST
from lungrisk.explain.runs import StageRun
from lungrisk.serving.common import NODULE_STAGE

STAGE_NUMBER = {"clinical": 1, "ct": 2, NODULE_STAGE: 2, "fusion": 3}
STAGE_LABEL = {
    "clinical": "Stage 1: clinical risk model",
    "ct": "Stage 2: whole-scan CT model",
    NODULE_STAGE: "Stage 2: 3D nodule malignancy model (patient score)",
    "fusion": "Stage 3: fusion of clinical and CT",
}
# The metrics.json entry of each stage's held-out test patients. A nodule run is scored
# per patient there (its highest nodule), as its prediction file and Stage 3 use it.
TEST_ENTRY = {"clinical": "test", "ct": "test", NODULE_STAGE: "test_patient", "fusion": "test"}
# Why a run's numbers only test the pipeline: they come from synthetic data.
SYNTHETIC_COHORT = (
    "Synthetic cohort (make synthetic-clinical): made-up patients with outcomes drawn from "
    "PLCOm2012. A test of the pipeline, not a result."
)
SYNTHETIC_DEMO = (
    "Synthetic demo (make demo): made-up patients and scans. A test of the pipeline, not a result."
)
DEMO_DIR = ("data", "demo")  # everything the demo writes is under data/demo (lungrisk.demo)

SAVED = ("auc", "auc_ci_low", "auc_ci_high", "ci_level", "n_bootstrap", "brier", "n", "n_positive")


def _reports_dir(config: Mapping[str, Any]) -> Path:
    return Path(str((config.get("paths") or {}).get("reports_dir") or "reports"))


def synthetic_reason(
    config: Mapping[str, Any], run_dir: Path, *, follow_inputs: bool = True
) -> str | None:
    """Why a run is a pipeline test on synthetic data (``None`` if it is not one).

    From the run's saved config: ``data.source: synthetic`` (the synthetic cohort), or
    runs written under ``data/demo`` (the synthetic demo). A fusion run is one too when
    a run it took predictions from is (``inputs`` of its ``artifacts.json``, files named
    ``<run>_<stage>.csv``). Input runs that cannot be found are not guessed at.
    """
    data = config.get("data") or {}
    if isinstance(data, Mapping) and data.get("source") == "synthetic":
        return SYNTHETIC_COHORT
    reports_dir = _reports_dir(config)
    if reports_dir.parts[:2] == DEMO_DIR:
        return SYNTHETIC_DEMO
    if not follow_inputs:
        return None
    artifacts = run_dir / "artifacts.json"
    if not artifacts.is_file():
        return None
    try:
        inputs = json.loads(artifacts.read_text(encoding="utf-8")).get("inputs") or {}
    except (json.JSONDecodeError, AttributeError):
        return None
    for input_stage, path in inputs.items() if isinstance(inputs, Mapping) else []:
        name = Path(str(path)).name
        suffix = f"_{input_stage}.csv"
        if not name.endswith(suffix):
            continue
        input_dir = reports_dir / "runs" / name[: -len(suffix)]
        config_path = input_dir / "config.yaml"
        if not config_path.is_file():
            continue
        input_config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        reason = synthetic_reason(input_config, input_dir, follow_inputs=False)
        if reason is not None:
            return f"Built on {input_stage} predictions of a run on synthetic data. {reason}"
    return None


def stage_metrics(run: StageRun, stage: str) -> dict[str, Any]:
    """The run's saved test metrics with ROC and calibration points (see module doc)."""
    if stage not in TEST_ENTRY:
        raise ValueError(f"Unknown stage {stage!r}")
    path = run.run_dir / "metrics.json"
    if not path.is_file():
        raise FileNotFoundError(f"Run {run.name!r} has no metrics.json")
    entry = TEST_ENTRY[stage]
    metrics = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(metrics.get(entry), dict):
        raise ValueError(f"Run {run.name!r} has no {entry!r} metrics")
    saved = {k: metrics[entry].get(k) for k in SAVED}

    label_col = run.config["data"]["label_col"]
    preds = run.predictions
    test = preds[preds[SPLIT_COL] == TEST]
    if test.empty:
        raise ValueError(f"Run {run.name!r} has no test predictions")
    y, p = test[label_col].to_numpy(), test[PROB_COL].to_numpy(dtype=float)
    n_bins = int((run.config.get("evaluation") or {}).get("calibration_bins", 10))
    out: dict[str, Any] = {
        "stage": stage,
        "stage_number": STAGE_NUMBER[stage],
        "label": STAGE_LABEL[stage],
        "run": run.name,
        "split": "test",
        "unit": "patient",
        **saved,
        "roc": roc_points(y, p),
        "calibration": calibration_points(y, p, n_bins=n_bins),
        "calibration_bins": n_bins,
        "auc_difference": None,
    }
    reason = synthetic_reason(run.config, run.run_dir)
    out["pipeline_test"] = reason is not None
    out["pipeline_test_reason"] = reason
    diff = metrics.get("auc_difference")
    if stage == "fusion" and isinstance(diff, dict) and isinstance(diff.get("test"), dict):
        out["auc_difference"] = diff["test"]
    return out
