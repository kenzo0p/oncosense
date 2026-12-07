"""Saved test-set evaluation of a served run, for ``GET /api/model/metrics``.

AUC with its bootstrap CI and the Brier score are read from the run's ``metrics.json``
(written by ``Run.evaluate_binary``); the ROC and calibration points are computed from
the run's saved test predictions, binned as the run's calibration plot. Everything is an
aggregate over the held-out test patients: no patient IDs, labels or single predictions.

No torch, xgboost or shap. Tests in ``tests/test_api_dashboard.py``.
"""

from __future__ import annotations

import json
from typing import Any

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
SAVED = ("auc", "auc_ci_low", "auc_ci_high", "ci_level", "n_bootstrap", "brier", "n", "n_positive")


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
    diff = metrics.get("auc_difference")
    if stage == "fusion" and isinstance(diff, dict) and isinstance(diff.get("test"), dict):
        out["auc_difference"] = diff["test"]
    return out
