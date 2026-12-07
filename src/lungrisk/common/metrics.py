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

To compare two models on the same patients, :func:`bootstrap_auc_difference` gives a
paired bootstrap CI for AUC(a) - AUC(b): both models are scored on the same resamples,
so the correlation between their predictions is kept.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator, Mapping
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


@dataclass(frozen=True)
class AUCDifference:
    """AUC(a) - AUC(b) on the same patients, with a paired bootstrap CI."""

    delta: float
    auc_a: float
    auc_b: float
    ci_low: float
    ci_high: float
    ci_level: float
    n: int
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
    aucs = [
        roc_auc_score(y_true[idx], y_prob[idx])
        for idx in _bootstrap_draws(y_true, seed, n_bootstrap, ci_level, groups)
    ]
    low, high = _percentile_ci(aucs, n_bootstrap, ci_level)
    return low, high, len(aucs)


def bootstrap_auc_difference(
    y_true: ArrayLike,
    prob_a: ArrayLike,
    prob_b: ArrayLike,
    *,
    seed: int,
    n_bootstrap: int = 2000,
    ci_level: float = 0.95,
    groups: ArrayLike | None = None,
) -> AUCDifference:
    """Paired percentile bootstrap CI for AUC(a) - AUC(b) on the same rows.

    Both models are scored on every resample (same rows), so the CI accounts for their
    predictions being correlated. A CI that excludes 0 means a difference at the chosen
    level. ``groups`` (patient IDs) resamples whole patients, as in
    :func:`bootstrap_auc_ci`; the same ``seed`` gives the same resamples.
    """
    y_true, prob_a = _validate_binary_inputs(y_true, prob_a)
    _, prob_b = _validate_binary_inputs(y_true, prob_b)
    deltas = [
        roc_auc_score(y_true[idx], prob_a[idx]) - roc_auc_score(y_true[idx], prob_b[idx])
        for idx in _bootstrap_draws(y_true, seed, n_bootstrap, ci_level, groups)
    ]
    low, high = _percentile_ci(deltas, n_bootstrap, ci_level)
    auc_a, auc_b = float(roc_auc_score(y_true, prob_a)), float(roc_auc_score(y_true, prob_b))
    return AUCDifference(
        delta=auc_a - auc_b,
        auc_a=auc_a,
        auc_b=auc_b,
        ci_low=low,
        ci_high=high,
        ci_level=ci_level,
        n=len(y_true),
        n_bootstrap=n_bootstrap,
        n_bootstrap_valid=len(deltas),
    )


def _bootstrap_draws(
    y_true: np.ndarray,
    seed: int,
    n_bootstrap: int,
    ci_level: float,
    groups: ArrayLike | None,
) -> Iterator[np.ndarray]:
    """Yield row indices of each resample that has both classes (AUC is undefined otherwise)."""
    if not 0 < ci_level < 1:
        raise ValueError("ci_level must be in (0, 1)")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be >= 1")
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if groups is not None:
        groups = np.asarray(groups)
        if len(groups) != n:
            raise ValueError("groups must have one entry per row")
        _, inverse = np.unique(groups, return_inverse=True)
        rows_by_group = [np.flatnonzero(inverse == g) for g in range(inverse.max() + 1)]
        n_groups = len(rows_by_group)
    for _ in range(n_bootstrap):
        if groups is None:
            idx = rng.integers(0, n, size=n)
        else:
            picks = rng.integers(0, n_groups, size=n_groups)
            idx = np.concatenate([rows_by_group[g] for g in picks])
        yt = y_true[idx]
        if yt.min() != yt.max():
            yield idx


def _percentile_ci(values: list[float], n_bootstrap: int, ci_level: float) -> tuple[float, float]:
    n_valid = len(values)
    if n_valid == 0:
        raise ValueError("No bootstrap resample contained both classes")
    if n_valid < 0.9 * n_bootstrap:
        warnings.warn(
            f"Only {n_valid}/{n_bootstrap} bootstrap resamples had both classes; "
            "the CI may be unreliable (too few positives?).",
            RuntimeWarning,
            stacklevel=3,
        )
    alpha = (1 - ci_level) / 2
    low, high = np.quantile(values, [alpha, 1 - alpha])
    return float(low), float(high)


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


@dataclass(frozen=True)
class OperatingPoint:
    """Sensitivity at a target specificity on the empirical ROC curve, with a bootstrap CI.

    ``threshold``: predictions ``>= threshold`` count as positive at this point; reuse it
    on other patients only if it was chosen on training-side patients (CLAUDE.md rule 1).
    """

    specificity_target: float
    sensitivity: float
    specificity: float  # achieved (>= target)
    threshold: float
    sensitivity_ci_low: float
    sensitivity_ci_high: float
    ci_level: float
    n_bootstrap_valid: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check_target(specificity: float) -> None:
    if not 0 < specificity < 1:
        raise ValueError("specificity must be in (0, 1)")


def _roc_point(y: np.ndarray, p: np.ndarray, specificity: float) -> tuple[float, float, float]:
    """(sensitivity, achieved specificity, threshold): the highest sensitivity among the
    ROC points with specificity >= ``specificity``; of equal ones, the most specific."""
    from sklearn.metrics import roc_curve

    fpr, tpr, thresholds = roc_curve(y, p, drop_intermediate=False)
    ok = np.flatnonzero(1.0 - fpr >= specificity - 1e-12)  # includes (fpr 0, threshold inf)
    i = ok[np.argmax(tpr[ok])]  # first maximum: the lowest fpr with that sensitivity
    return float(tpr[i]), float(1.0 - fpr[i]), float(thresholds[i])


def sensitivity_at_specificity(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    specificity: float,
    seed: int,
    n_bootstrap: int = 2000,
    ci_level: float = 0.95,
    groups: ArrayLike | None = None,
) -> OperatingPoint:
    """Sensitivity at ``specificity`` read off the ROC curve of these predictions, with a
    percentile bootstrap CI (patients resampled when ``groups`` is given).

    The threshold is chosen on the same rows it is scored on (a property of the ROC
    curve, like AUC). For a threshold applied to new patients, take ``threshold`` from
    validation patients and score with :func:`sensitivity_specificity`.
    """
    _check_target(specificity)
    y, p = _validate_binary_inputs(y_true, y_prob)
    sens, spec, threshold = _roc_point(y, p, specificity)
    values = [
        _roc_point(y[idx], p[idx], specificity)[0]
        for idx in _bootstrap_draws(y, seed, n_bootstrap, ci_level, groups)
    ]
    low, high = _percentile_ci(values, n_bootstrap, ci_level)
    return OperatingPoint(
        specificity_target=specificity,
        sensitivity=sens,
        specificity=spec,
        threshold=threshold,
        sensitivity_ci_low=low,
        sensitivity_ci_high=high,
        ci_level=ci_level,
        n_bootstrap_valid=len(values),
    )


def sensitivity_specificity(
    y_true: ArrayLike, y_prob: ArrayLike, threshold: float
) -> tuple[float, float]:
    """(sensitivity, specificity) when predictions ``>= threshold`` are called positive."""
    y, p = _validate_binary_inputs(y_true, y_prob)
    if np.isnan(threshold):
        raise ValueError("threshold is NaN")
    called = p >= threshold
    return float(called[y == 1].mean()), float((~called[y == 0]).mean())


@dataclass(frozen=True)
class CalibrationFit:
    slope: float  # 1 = ideal; < 1: predictions too extreme
    intercept: float  # calibration-in-the-large; 0 = ideal; < 0: risks over-estimated

    def to_dict(self) -> dict[str, float]:
        return {"calibration_slope": self.slope, "calibration_intercept": self.intercept}


def roc_points(y_true: ArrayLike, y_prob: ArrayLike) -> list[dict[str, float]]:
    """The ROC curve as ``[{"fpr", "tpr"}]`` from (0, 0) to (1, 1), for plotting.

    ``sklearn.metrics.roc_curve`` with collinear points dropped; the thresholds (the
    model's scores) are left out, so only rates, never single predictions, are returned.
    """
    from sklearn.metrics import roc_curve

    y_true, y_prob = _validate_binary_inputs(y_true, y_prob)
    fpr, tpr, _ = roc_curve(y_true, y_prob, drop_intermediate=True)
    return [{"fpr": float(f), "tpr": float(t)} for f, t in zip(fpr, tpr, strict=True)]


def calibration_points(
    y_true: ArrayLike, y_prob: ArrayLike, *, n_bins: int = 10, strategy: str = "uniform"
) -> list[dict[str, float | int]]:
    """The points of :func:`plot_calibration`, one per non-empty bin: ``mean_predicted``,
    ``observed`` (fraction of positives) and ``count``.

    Binned exactly as ``sklearn.calibration.calibration_curve`` (which the plot uses), so
    the points match the saved figure; it does not return the counts, hence the copy.
    """
    y_true, y_prob = _validate_binary_inputs(y_true, y_prob)
    if not isinstance(n_bins, int) or isinstance(n_bins, bool) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")
    if strategy == "uniform":
        bins = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "quantile":
        bins = np.percentile(y_prob, np.linspace(0, 1, n_bins + 1) * 100)
    else:
        raise ValueError("strategy must be 'uniform' or 'quantile'")
    ids = np.searchsorted(bins[1:-1], y_prob)
    sums = np.bincount(ids, weights=y_prob, minlength=n_bins)
    positives = np.bincount(ids, weights=y_true, minlength=n_bins)
    counts = np.bincount(ids, minlength=n_bins)
    return [
        {
            "mean_predicted": float(sums[i] / counts[i]),
            "observed": float(positives[i] / counts[i]),
            "count": int(counts[i]),
        }
        for i in np.flatnonzero(counts)
    ]


def calibration_slope_intercept(
    y_true: ArrayLike, y_prob: ArrayLike, *, max_iter: int = 100
) -> CalibrationFit:
    """Logistic recalibration of predicted probabilities against outcomes.

    * slope: ``b`` in ``logit P(y=1) = a + b * logit(p)``;
    * intercept: ``a`` in ``logit P(y=1) = a + logit(p)`` (slope fixed at 1, i.e.
      calibration-in-the-large).

    Definitions: Van Calster B, McLernon DJ, van Smeden M, Wynants L, Steyerberg EW.
    Calibration: the Achilles heel of predictive analytics. BMC Med. 2019;17(1):230.
    doi:10.1186/s12916-019-1466-7. Probabilities of exactly 0 or 1 are moved inside
    (0, 1) by the smallest float step so their logit is finite.
    """
    from sklearn.linear_model import LogisticRegression

    y, p = _validate_binary_inputs(y_true, y_prob)
    tiny = np.finfo(float).eps
    lp = np.log(np.clip(p, tiny, 1 - tiny) / (1 - np.clip(p, tiny, 1 - tiny)))
    slope = float(LogisticRegression(C=np.inf, max_iter=1000).fit(lp.reshape(-1, 1), y).coef_[0, 0])
    a = 0.0
    for _ in range(max_iter):  # Newton steps for the offset model (one parameter)
        q = 1.0 / (1.0 + np.exp(-(a + lp)))
        step = float(np.sum(y - q) / max(np.sum(q * (1 - q)), 1e-300))
        a += step
        if abs(step) < 1e-10:
            break
    return CalibrationFit(slope=slope, intercept=float(a))


def plot_calibration_comparison(
    curves: Mapping[str, tuple[ArrayLike, ArrayLike]],
    path: str | Path,
    *,
    n_bins: int = 10,
    strategy: str = "uniform",
    title: str | None = None,
) -> Path:
    """One reliability diagram with a curve per model: ``curves[name] = (y_true, y_prob)``
    (e.g. clinical only, CT only and fused on the same patients). No pyplot (headless)."""
    if not curves:
        raise ValueError("No curves to plot")
    fig = Figure(figsize=(5.5, 6), layout="constrained")
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfectly calibrated")
    for name, (y_true, y_prob) in curves.items():
        y, p = _validate_binary_inputs(y_true, y_prob)
        frac_pos, mean_pred = calibration_curve(y, p, n_bins=n_bins, strategy=strategy)
        brier = brier_score_loss(y, p)
        ax.plot(mean_pred, frac_pos, marker="o", label=f"{name} (Brier = {brier:.3f}, n={len(y)})")
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Predicted probability",
        ylabel="Observed fraction of positives",
        title=title or "Calibration",
    )
    fig.legend(loc="outside lower center", ncols=2, fontsize="small")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    return path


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
