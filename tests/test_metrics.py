import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from lungrisk.common.metrics import (
    bootstrap_auc_ci,
    bootstrap_auc_difference,
    calibration_points,
    calibration_slope_intercept,
    evaluate_binary,
    plot_calibration,
    plot_calibration_comparison,
    roc_points,
    sensitivity_at_specificity,
    sensitivity_specificity,
)


def test_evaluate_binary_reports_auc_ci_and_brier(scores):
    y, p = scores
    m = evaluate_binary(y, p, seed=0, n_bootstrap=300)
    assert m.auc == pytest.approx(roc_auc_score(y, p))
    assert m.auc_ci_low < m.auc < m.auc_ci_high
    assert m.brier == pytest.approx(np.mean((p - y) ** 2))
    assert m.n == len(y)
    assert m.n_positive == int(y.sum())
    assert m.ci_level == 0.95
    assert set(m.to_dict()) >= {"auc", "auc_ci_low", "auc_ci_high", "brier"}


def test_bootstrap_is_seeded(scores):
    y, p = scores
    a = bootstrap_auc_ci(y, p, seed=3, n_bootstrap=200)
    b = bootstrap_auc_ci(y, p, seed=3, n_bootstrap=200)
    c = bootstrap_auc_ci(y, p, seed=4, n_bootstrap=200)
    assert a == b
    assert a != c


def test_perfect_classifier():
    y = np.array([0, 0, 0, 1, 1, 1] * 10)
    p = y.astype(float)
    m = evaluate_binary(y, p, seed=0, n_bootstrap=100)
    assert m.auc == m.auc_ci_low == m.auc_ci_high == 1.0
    assert m.brier == 0.0


def test_patient_cluster_bootstrap_widens_ci_for_duplicated_rows(scores):
    """Repeating every row 5x must not shrink the CI when patients are resampled."""
    y, p = scores
    groups = np.arange(len(y))
    lo1, hi1, _ = bootstrap_auc_ci(y, p, seed=0, n_bootstrap=400, groups=groups)
    y5, p5, g5 = np.repeat(y, 5), np.repeat(p, 5), np.repeat(groups, 5)
    lo_naive, hi_naive, _ = bootstrap_auc_ci(y5, p5, seed=0, n_bootstrap=400)
    lo_grp, hi_grp, _ = bootstrap_auc_ci(y5, p5, seed=0, n_bootstrap=400, groups=g5)
    assert (hi_naive - lo_naive) < (hi1 - lo1)  # row bootstrap is over-confident
    assert (hi_grp - lo_grp) == pytest.approx(hi1 - lo1, rel=0.25)


@pytest.mark.parametrize(
    ("y", "p", "match"),
    [
        ([0, 1, 1], [0.1, 0.2], "Length"),
        ([1, 1, 1], [0.1, 0.2, 0.3], "both classes"),
        ([0, 2, 1], [0.1, 0.2, 0.3], "only 0 and 1"),
        ([0, 1, 1], [0.1, 1.2, 0.3], r"\[0, 1\]"),
        ([0, 1, 1], [0.1, np.nan, 0.3], "NaN"),
    ],
)
def test_input_validation(y, p, match):
    with pytest.raises(ValueError, match=match):
        evaluate_binary(y, p, seed=0, n_bootstrap=10)


def test_plot_calibration_writes_png(tmp_path, scores):
    y, p = scores
    out = plot_calibration(y, p, tmp_path / "figs" / "cal.png", n_bins=5)
    assert out.exists()
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_plot_calibration_comparison_writes_one_png(tmp_path, scores):
    y, p = scores
    curves = {"clinical": (y, p), "ct": (y, 1 - p), "fused": (y, np.sqrt(p))}
    before = p.copy()
    out = plot_calibration_comparison(curves, tmp_path / "figs" / "cmp.png", n_bins=5, title="t")
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    np.testing.assert_array_equal(p, before)


def test_plot_calibration_comparison_errors(tmp_path, scores):
    y, p = scores
    with pytest.raises(ValueError, match="No curves"):
        plot_calibration_comparison({}, tmp_path / "cmp.png")
    with pytest.raises(ValueError):
        plot_calibration_comparison({"bad": (y, p * 2)}, tmp_path / "cmp.png")
    assert not (tmp_path / "cmp.png").exists()


def test_auc_difference_of_a_model_with_itself_is_zero(scores):
    y, p = scores
    d = bootstrap_auc_difference(y, p, p, seed=0, n_bootstrap=200)
    assert d.delta == d.ci_low == d.ci_high == 0.0
    assert d.auc_a == d.auc_b == pytest.approx(roc_auc_score(y, p))


def test_auc_difference_detects_a_better_model(scores):
    y, p = scores
    rng = np.random.default_rng(5)
    worse = np.clip(p + rng.normal(0, 0.3, size=len(p)), 0, 1)
    d = bootstrap_auc_difference(y, p, worse, seed=0, n_bootstrap=500)
    assert d.delta == pytest.approx(roc_auc_score(y, p) - roc_auc_score(y, worse))
    assert 0 < d.ci_low < d.delta < d.ci_high
    assert d.n == len(y) and d.n_bootstrap_valid == 500
    flipped = bootstrap_auc_difference(y, worse, p, seed=0, n_bootstrap=500)
    assert flipped.delta == pytest.approx(-d.delta)
    assert (flipped.ci_low, flipped.ci_high) == pytest.approx((-d.ci_high, -d.ci_low))


def test_paired_ci_is_narrower_than_unpaired(scores):
    """Pairing keeps the correlation between two similar models; this is why it is used."""
    y, p = scores
    rng = np.random.default_rng(6)
    q = np.clip(p + rng.normal(0, 0.05, size=len(p)), 0, 1)  # nearly the same model
    d = bootstrap_auc_difference(y, p, q, seed=0, n_bootstrap=300)
    lo_p, hi_p, _ = bootstrap_auc_ci(y, p, seed=0, n_bootstrap=300)
    assert (d.ci_high - d.ci_low) < (hi_p - lo_p) / 2


def test_auc_difference_is_seeded_and_uses_groups(scores):
    y, p = scores
    q = p[::-1].copy()
    a = bootstrap_auc_difference(y, p, q, seed=1, n_bootstrap=100)
    assert a == bootstrap_auc_difference(y, p, q, seed=1, n_bootstrap=100)
    assert a != bootstrap_auc_difference(y, p, q, seed=2, n_bootstrap=100)
    groups = np.arange(len(y))
    # One row per patient: the patient bootstrap draws the same rows as the row bootstrap.
    g = bootstrap_auc_difference(y, p, q, seed=1, n_bootstrap=100, groups=groups)
    assert g.ci_low == pytest.approx(a.ci_low) and g.ci_high == pytest.approx(a.ci_high)
    assert set(a.to_dict()) >= {"delta", "ci_low", "ci_high", "ci_level", "n"}


@pytest.mark.parametrize(
    ("p_b", "kwargs", "match"),
    [
        ([0.1, 0.2], {}, "Length"),
        ([0.1, 0.2, np.nan, 0.4], {}, "NaN"),
        ([0.1, 0.2, 0.3, 1.5], {}, r"\[0, 1\]"),
        ([0.1, 0.2, 0.3, 0.4], {"ci_level": 1.0}, "ci_level"),
        ([0.1, 0.2, 0.3, 0.4], {"n_bootstrap": 0}, "n_bootstrap"),
        ([0.1, 0.2, 0.3, 0.4], {"groups": [1, 2]}, "groups"),
    ],
)
def test_auc_difference_input_validation(p_b, kwargs, match):
    y, p_a = [0, 1, 0, 1], [0.2, 0.9, 0.3, 0.6]
    with pytest.raises(ValueError, match=match):
        bootstrap_auc_difference(y, p_a, p_b, seed=0, **kwargs)


# --- calibration slope and intercept ---------------------------------------------------


def _draw(a, b, n=40000, seed=0):
    """Outcomes with logit P(y=1) = a + b * logit(p) for random predictions p."""
    rng = np.random.default_rng(seed)
    lp = rng.normal(-1.0, 1.2, size=n)
    p = 1 / (1 + np.exp(-lp))
    y = (rng.random(n) < 1 / (1 + np.exp(-(a + b * lp)))).astype(int)
    return y, p


def test_calibration_of_a_calibrated_model_is_slope_1_intercept_0():
    fit = calibration_slope_intercept(*_draw(0.0, 1.0))
    assert fit.slope == pytest.approx(1.0, abs=0.05)
    assert fit.intercept == pytest.approx(0.0, abs=0.05)


def test_calibration_detects_overfitting_and_overprediction():
    y, p = _draw(0.0, 0.5)  # predictions too extreme -> slope < 1
    assert calibration_slope_intercept(y, p).slope == pytest.approx(0.5, abs=0.05)
    y, p = _draw(-1.0, 1.0)  # risk overestimated -> intercept < 0
    assert calibration_slope_intercept(y, p).intercept == pytest.approx(-1.0, abs=0.05)


def test_calibration_intercept_is_calibration_in_the_large():
    """With the slope fixed at 1 the fitted offset makes mean predicted = observed."""
    y, p = _draw(0.4, 0.7, n=5000, seed=3)
    a = calibration_slope_intercept(y, p).intercept
    lp = np.log(p / (1 - p))
    assert np.mean(1 / (1 + np.exp(-(a + lp)))) == pytest.approx(y.mean(), abs=1e-8)


def test_calibration_handles_probabilities_of_0_and_1_and_reports_names():
    y = np.array([0, 0, 1, 1, 0, 1])
    p = np.array([0.0, 0.2, 0.7, 1.0, 0.4, 0.6])
    fit = calibration_slope_intercept(y, p)
    assert np.isfinite(fit.slope) and np.isfinite(fit.intercept)
    assert set(fit.to_dict()) == {"calibration_slope", "calibration_intercept"}
    with pytest.raises(ValueError):
        calibration_slope_intercept([0, 1], [0.5])


# --- sensitivity at a fixed specificity --------------------------------------------------


def brute_force_sensitivity(y, p, specificity):
    """Highest sensitivity over all thresholds t (positive: p >= t) with spec >= target."""
    best = 0.0
    for t in [*np.unique(p), np.inf]:
        called = p >= t
        if (~called[y == 0]).mean() >= specificity:
            best = max(best, called[y == 1].mean())
    return best


def test_sensitivity_at_specificity_worked_example():
    y = np.array([0] * 10 + [1] * 10)
    neg = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    pos = [0.3, 0.5, 0.6, 0.7, 0.8, 0.92, 0.96, 0.97, 0.98, 0.99]
    p = np.array(neg + pos)
    point = sensitivity_at_specificity(y, p, specificity=0.9, seed=0, n_bootstrap=200)
    # p >= 0.92: 5 of 10 malignant called, 1 of 10 benign (0.95) -> specificity 0.9.
    assert (point.sensitivity, point.specificity, point.threshold) == (0.5, 0.9, 0.92)
    assert sensitivity_specificity(y, p, point.threshold) == (0.5, 0.9)
    assert point.sensitivity_ci_low <= point.sensitivity <= point.sensitivity_ci_high
    assert point.to_dict()["specificity_target"] == 0.9


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("specificity", [0.5, 0.9, 0.95])
def test_sensitivity_at_specificity_matches_brute_force(seed, specificity):
    rng = np.random.default_rng(seed)
    y = (rng.random(60) < 0.4).astype(int)
    y[:2] = [0, 1]
    p = np.round(np.clip(0.4 * y + rng.normal(0.3, 0.2, 60), 0, 1), 2)  # with ties
    point = sensitivity_at_specificity(y, p, specificity=specificity, seed=0, n_bootstrap=20)
    assert point.sensitivity == pytest.approx(brute_force_sensitivity(y, p, specificity))
    assert point.specificity >= specificity
    sens, spec = sensitivity_specificity(y, p, point.threshold)
    assert (sens, spec) == pytest.approx((point.sensitivity, point.specificity))


def test_sensitivity_at_specificity_is_seeded_and_resamples_patients(scores):
    y, p = scores
    kwargs = {"specificity": 0.9, "n_bootstrap": 300}
    a = sensitivity_at_specificity(y, p, seed=1, **kwargs)
    assert a == sensitivity_at_specificity(y, p, seed=1, **kwargs)
    assert 0 <= a.sensitivity_ci_low <= a.sensitivity <= a.sensitivity_ci_high <= 1
    # Each patient twice: the patient bootstrap matches the bootstrap of the single rows.
    y2, p2, groups = np.repeat(y, 2), np.repeat(p, 2), np.repeat(np.arange(len(y)), 2)
    b = sensitivity_at_specificity(y2, p2, seed=1, groups=groups, **kwargs)
    assert b.sensitivity == a.sensitivity
    assert (b.sensitivity_ci_low, b.sensitivity_ci_high) == pytest.approx(
        (a.sensitivity_ci_low, a.sensitivity_ci_high), abs=0.05
    )


def test_perfect_classifier_has_full_sensitivity_at_any_specificity():
    y, p = np.array([0, 0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    point = sensitivity_at_specificity(y, p, specificity=0.99, seed=0, n_bootstrap=50)
    assert (point.sensitivity, point.specificity, point.threshold) == (1.0, 1.0, 0.8)


def test_operating_point_inputs_are_not_mutated(scores):
    y, p = scores
    y0, p0 = y.copy(), p.copy()
    sensitivity_at_specificity(y, p, specificity=0.9, seed=0, n_bootstrap=20)
    sensitivity_specificity(y, p, 0.5)
    np.testing.assert_array_equal(y, y0)
    np.testing.assert_array_equal(p, p0)


@pytest.mark.parametrize("specificity", [0.0, 1.0, 1.5, -0.1])
def test_specificity_target_must_be_inside_0_1(scores, specificity):
    y, p = scores
    with pytest.raises(ValueError, match="specificity"):
        sensitivity_at_specificity(y, p, specificity=specificity, seed=0)


@pytest.mark.parametrize(
    ("y", "p"),
    [([0, 1, 1], [0.1, np.nan, 0.3]), ([1, 1, 1], [0.1, 0.2, 0.3]), ([], [])],
)
def test_operating_point_rejects_bad_inputs(y, p):
    with pytest.raises(ValueError):
        sensitivity_at_specificity(y, p, specificity=0.9, seed=0)


def test_sensitivity_specificity_at_a_threshold():
    y, p = [0, 0, 1, 1], [0.2, 0.6, 0.6, 0.9]
    assert sensitivity_specificity(y, p, 0.6) == (1.0, 0.5)  # p >= threshold is positive
    assert sensitivity_specificity(y, p, 0.61) == (0.5, 1.0)
    assert sensitivity_specificity(y, p, np.inf) == (0.0, 1.0)
    with pytest.raises(ValueError, match="NaN"):
        sensitivity_specificity(y, p, np.nan)


# --- ROC and calibration points (the dashboard's curves) -------------------------------


def test_roc_points_run_from_0_0_to_1_1_and_keep_the_auc(scores):
    y, p = scores
    y_copy, p_copy = y.copy(), p.copy()
    points = roc_points(y, p)
    assert points[0] == {"fpr": 0.0, "tpr": 0.0} and points[-1] == {"fpr": 1.0, "tpr": 1.0}
    fpr, tpr = [q["fpr"] for q in points], [q["tpr"] for q in points]
    assert fpr == sorted(fpr) and tpr == sorted(tpr)
    assert np.trapezoid(tpr, fpr) == pytest.approx(roc_auc_score(y, p))
    assert all(set(q) == {"fpr", "tpr"} for q in points)  # no thresholds (scores)
    assert np.array_equal(y, y_copy) and np.array_equal(p, p_copy)


@pytest.mark.parametrize("strategy", ["uniform", "quantile"])
@pytest.mark.parametrize("n_bins", [1, 5, 10])
def test_calibration_points_match_the_calibration_plot(scores, strategy, n_bins):
    from sklearn.calibration import calibration_curve

    y, p = scores
    points = calibration_points(y, p, n_bins=n_bins, strategy=strategy)
    frac, mean = calibration_curve(y, p, n_bins=n_bins, strategy=strategy)
    assert [q["observed"] for q in points] == pytest.approx(list(frac))
    assert [q["mean_predicted"] for q in points] == pytest.approx(list(mean))
    assert sum(q["count"] for q in points) == len(y)
    assert all(q["count"] > 0 for q in points)


def test_calibration_points_skip_empty_bins():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.05, 0.08, 0.92, 0.97])
    assert calibration_points(y, p, n_bins=10) == [
        {"mean_predicted": pytest.approx(0.065), "observed": 0.5, "count": 2},
        {"mean_predicted": pytest.approx(0.945), "observed": 0.5, "count": 2},
    ]


@pytest.mark.parametrize(
    ("y", "p", "kwargs", "match"),
    [
        ([0, 1], [0.1, np.nan], {}, "NaN"),
        ([0, 0], [0.1, 0.2], {}, "both classes"),
        ([0, 1], [0.1], {}, "Length"),
        ([0, 1], [0.1, 1.2], {}, r"\[0, 1\]"),
        ([], [], {}, "both classes"),
        ([0, 1], [0.1, 0.2], {"n_bins": 0}, "n_bins"),
        ([0, 1], [0.1, 0.2], {"strategy": "other"}, "strategy"),
    ],
)
def test_curve_point_errors(y, p, kwargs, match):
    with pytest.raises(ValueError, match=match):
        calibration_points(y, p, **kwargs)
    if not kwargs:
        with pytest.raises(ValueError, match=match):
            roc_points(y, p)
