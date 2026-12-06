"""Stage 1 evaluation: every model and PLCOm2012 on the same validation and test patients.

For each model and split (CLAUDE.md rule 2), through ``Run.evaluate_binary``:

* ROC AUC with a percentile bootstrap 95% CI (``evaluation.n_bootstrap`` resamples of
  patients, 1 000 in ``configs/clinical.yaml``),
* Brier score,
* calibration plot (``evaluation.calibration_bins`` equal-width bins, 10 in the config),
* calibration slope and intercept (``lungrisk.common.metrics.calibration_slope_intercept``).

All of it goes to ``metrics.json`` under ``<split>_<model>`` and one row per model and
split to a comparison table (``stage1_metrics.csv`` in the run folder, and a copy at
``evaluation.comparison_csv``, e.g. ``reports/stage1_metrics.csv``). Aggregates only.

PLCOm2012 is undefined for some people (never smokers, missing inputs, a race group
without a coefficient); it is evaluated on the others and the table says how many were
left out (``n_not_applicable``). Tests in ``tests/test_clinical_evaluate.py``.
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from lungrisk.common.log import get_logger
from lungrisk.common.metrics import calibration_slope_intercept
from lungrisk.common.tracking import Run

logger = get_logger(__name__)

PLCOM2012 = "plcom2012"
COMPARISON_FILE = "stage1_metrics.csv"
COMPARISON_COLUMNS = [
    "model",
    "split",
    "n",
    "n_positive",
    "n_not_applicable",
    "auc",
    "auc_ci_low",
    "auc_ci_high",
    "ci_level",
    "brier",
    "calibration_slope",
    "calibration_intercept",
]


def evaluate_model(
    run: Run,
    model: str,
    split: str,
    y_true: ArrayLike,
    y_prob: ArrayLike,
    groups: ArrayLike,
) -> dict[str, Any]:
    """Metrics + calibration plot for one model on one split; returns the table row.

    Rows with a NaN probability (model not applicable) are left out and counted.
    """
    y, p, g = np.asarray(y_true), np.asarray(y_prob, dtype=float), np.asarray(groups)
    ok = ~np.isnan(p)
    if not ok.any():
        raise ValueError(f"{model} gives no probability for any {split} patient")
    if not ok.all():
        logger.warning(
            "%s is not applicable to %d of %d %s patients; evaluated on the rest",
            model,
            int((~ok).sum()),
            len(p),
            split,
        )
    key = f"{split}_{model}"
    metrics = run.evaluate_binary(key, y[ok], p[ok], groups=g[ok])
    calibration = calibration_slope_intercept(y[ok], p[ok])
    row = {
        "model": model,
        "split": split,
        "n_not_applicable": int((~ok).sum()),
        **metrics.to_dict(),
        **calibration.to_dict(),
    }
    run.save_metrics({key: {k: v for k, v in row.items() if k not in ("model", "split")}})
    return {c: row[c] for c in COMPARISON_COLUMNS}


def evaluate_all(
    run: Run,
    probabilities: Mapping[str, Mapping[str, ArrayLike]],
    outcomes: Mapping[str, ArrayLike],
    groups: Mapping[str, ArrayLike],
) -> pd.DataFrame:
    """Evaluate ``probabilities[model][split]`` against ``outcomes[split]``.

    Every model is scored on the same patients of a split (``groups[split]`` are their
    IDs, used to resample whole patients). Returns the comparison table.
    """
    rows = []
    for split in outcomes:
        for model, by_split in probabilities.items():
            if len(by_split[split]) != len(outcomes[split]):
                raise ValueError(f"{model}/{split}: predictions and outcomes differ in length")
            rows.append(
                evaluate_model(run, model, split, outcomes[split], by_split[split], groups[split])
            )
    return pd.DataFrame(rows, columns=COMPARISON_COLUMNS)


def save_comparison(run: Run, table: pd.DataFrame, copy_to: str | Path | None) -> list[Path]:
    """Write the comparison table to the run folder (and a copy to ``copy_to``)."""
    path = run.dir / COMPARISON_FILE
    table.to_csv(path, index=False, float_format="%.6g")
    paths = [path]
    if copy_to:
        copy = Path(copy_to)
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, copy)
        paths.append(copy)
    return paths


def format_comparison(table: pd.DataFrame) -> str:
    """Compact text version for the console."""
    shown = table.assign(
        auc_95ci=lambda t: [
            f"{a:.3f} ({lo:.3f}-{hi:.3f})"
            for a, lo, hi in zip(t["auc"], t["auc_ci_low"], t["auc_ci_high"], strict=True)
        ]
    )[["split", "model", "n", "auc_95ci", "brier", "calibration_slope", "calibration_intercept"]]
    return shown.to_string(index=False, float_format=lambda v: f"{v:.4f}")
