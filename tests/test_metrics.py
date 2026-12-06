import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from lungrisk.common.metrics import bootstrap_auc_ci, evaluate_binary, plot_calibration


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
