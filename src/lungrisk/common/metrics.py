"""Evaluation metrics for binary risk models.

Project rule (CLAUDE.md): every model reports
    * ROC AUC with a 95% bootstrap confidence interval,
    * the Brier score,
    * a calibration plot,
never accuracy alone. :func:`evaluate_binary` + :func:`plot_calibration` cover all three;
``tracking.Run.evaluate_binary`` calls both and saves the results.

Bootstrap: percentile method (Efron & Tibshirani, *An Introduction to the Bootstrap*,
1993, ch. 13). When ``groups`` (patient IDs) is given, whole patients are resampled
(cluster bootstrap), so multiple rows per patient do not make the CI too narrow.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.figure import Figure
from numpy.typing import ArrayLike
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score


@dataclass(frozen=True)
class BinaryMetrics:
    auc: float
    auc_ci_low: float
    auc_ci_high: float
    ci_level: float
    brier: float
    n: int
    n_positive: int
    n_bootstrap: int
    n_bootstrap_valid: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _validate_binary_inputs(y_true: ArrayLike, y_prob: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    if y_true.ndim != 1 or y_prob.ndim != 1:
        raise ValueError("y_true and y_prob must be 1-D")
    if len(y_true) != len(y_prob):
        raise ValueError(f"Length mismatch: y_true={len(y_true)}, y_prob={len(y_prob)}")
    if np.isnan(y_prob).any():
        raise ValueError("y_prob contains NaN")
    if not np.isin(y_true, (0, 1)).all():
        raise ValueError("y_true must contain only 0 and 1")
    if len(np.unique(y_true)) < 2:
        raise ValueError("y_true must contain both classes to compute AUC")
    if (y_prob < 0).any() or (y_prob > 1).any():
        raise ValueError("y_prob must be probabilities in [0, 1]")
    return y_true.astype(int), y_prob


def bootstrap_auc_ci(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    seed: int,
    n_bootstrap: int = 2000,
    ci_level: float = 0.95,
    groups: ArrayLike | None = None,
) -> tuple[float, float, int]:
    """Percentile bootstrap CI for ROC AUC.

    Args:
        y_true: Binary labels (0/1).
        y_prob: Predicted probabilities for the positive class.
        seed: Required. The CI must be reproducible.
        n_bootstrap: Number of bootstrap resamples.
        ci_level: Confidence level, e.g. 0.95.
        groups: Optional patient IDs, one per row. If given, patients are resampled.

    Returns:
        ``(ci_low, ci_high, n_valid)``, where ``n_valid`` counts the resamples that
        contained both classes (the others are skipped because AUC is undefined).
    """
    y_true, y_prob = _validate_binary_inputs(y_true, y_prob)
    if not 0 < ci_level < 1:
        raise ValueError("ci_level must be in (0, 1)")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be >= 1")

    rng = np.random.default_rng(seed)
    n = len(y_true)

    if groups is None:
        draws = (rng.integers(0, n, size=n) for _ in range(n_bootstrap))
    else:
        groups = np.asarray(groups)
        if len(groups) != n:
            raise ValueError("groups must have one entry per row")
        _, inverse = np.unique(groups, return_inverse=True)
        rows_by_group = [np.flatnonzero(inverse == g) for g in range(inverse.max() + 1)]
        n_groups = len(rows_by_group)
        draws = (
            np.concatenate([rows_by_group[g] for g in rng.integers(0, n_groups, size=n_groups)])
            for _ in range(n_bootstrap)
        )

    aucs = []
    for idx in draws:
        yt = y_true[idx]
        if yt.min() == yt.max():  # single class -> AUC undefined
            continue
        aucs.append(roc_auc_score(yt, y_prob[idx]))

    n_valid = len(aucs)
    if n_valid == 0:
        raise ValueError("No bootstrap resample contained both classes")
    if n_valid < 0.9 * n_bootstrap:
        warnings.warn(
            f"Only {n_valid}/{n_bootstrap} bootstrap resamples had both classes; "
            "the CI may be unreliable (too few positives?).",
            RuntimeWarning,
            stacklevel=2,
        )
    alpha = (1 - ci_level) / 2
    low, high = np.quantile(aucs, [alpha, 1 - alpha])
    return float(low), float(high), n_valid


def evaluate_binary(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    seed: int,
    n_bootstrap: int = 2000,
    ci_level: float = 0.95,
    groups: ArrayLike | None = None,
) -> BinaryMetrics:
    """AUC with bootstrap CI and Brier score. Pair with :func:`plot_calibration`."""
    y_true, y_prob = _validate_binary_inputs(y_true, y_prob)
    low, high, n_valid = bootstrap_auc_ci(
        y_true, y_prob, seed=seed, n_bootstrap=n_bootstrap, ci_level=ci_level, groups=groups
    )
    return BinaryMetrics(
        auc=float(roc_auc_score(y_true, y_prob)),
        auc_ci_low=low,
        auc_ci_high=high,
        ci_level=ci_level,
        brier=float(brier_score_loss(y_true, y_prob)),
        n=len(y_true),
        n_positive=int(y_true.sum()),
        n_bootstrap=n_bootstrap,
        n_bootstrap_valid=n_valid,
    )


def plot_calibration(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    path: str | Path,
    *,
    n_bins: int = 10,
    strategy: str = "uniform",
    title: str | None = None,
) -> Path:
    """Save a reliability diagram with a histogram of predicted probabilities.

    Uses matplotlib's object-oriented API (no pyplot), so it works headless.
    """
    y_true, y_prob = _validate_binary_inputs(y_true, y_prob)
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy=strategy)
    brier = brier_score_loss(y_true, y_prob)

    fig = Figure(figsize=(5, 6), layout="constrained")
    ax_cal, ax_hist = fig.subplots(2, 1, height_ratios=[3, 1], sharex=True)
    ax_cal.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfectly calibrated")
    ax_cal.plot(mean_pred, frac_pos, marker="o", label=f"Model (Brier = {brier:.3f})")
    ax_cal.set_ylabel("Observed fraction of positives")
    ax_cal.set_xlim(0, 1)
    ax_cal.set_ylim(0, 1)
    ax_cal.legend(loc="upper left")
    ax_cal.set_title(title or "Calibration")
    ax_hist.hist(y_prob, bins=n_bins, range=(0, 1), color="tab:blue", alpha=0.7)
    ax_hist.set_xlabel("Predicted probability")
    ax_hist.set_ylabel("Count")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    return path
