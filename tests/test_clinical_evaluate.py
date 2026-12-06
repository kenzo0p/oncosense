"""Stage 1 evaluation and comparison table (lungrisk.clinical.evaluate). Synthetic scores."""

import json

import numpy as np
import pandas as pd
import pytest

from lungrisk.clinical.evaluate import (
    COMPARISON_COLUMNS,
    COMPARISON_FILE,
    evaluate_all,
    evaluate_model,
    format_comparison,
    save_comparison,
)
from lungrisk.common.tracking import start_run


@pytest.fixture
def run(tmp_path):
    cfg = {
        "seed": 1,
        "run_name": "eval_test",
        "paths": {"reports_dir": str(tmp_path / "reports")},
        "evaluation": {"n_bootstrap": 200, "ci_level": 0.95, "calibration_bins": 10},
    }
    with start_run(cfg) as r:
        yield r


def _split(n, seed):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    good = 1 / (1 + np.exp(-(2 * y - 1 + rng.normal(size=n))))
    noise = rng.random(n)
    ids = np.array([f"P{seed}_{i}" for i in range(n)])
    return y, good, noise, ids


def test_evaluate_model_writes_metrics_plot_and_row(run):
    y, p, _, ids = _split(300, 0)
    row = evaluate_model(run, "lr", "test", y, p, ids)
    assert list(row) == COMPARISON_COLUMNS
    assert row["model"] == "lr" and row["split"] == "test"
    assert row["n"] == 300 and row["n_positive"] == int(y.sum()) and row["n_not_applicable"] == 0
    assert row["auc_ci_low"] <= row["auc"] <= row["auc_ci_high"] and row["ci_level"] == 0.95
    assert 0 <= row["brier"] <= 1 and np.isfinite(row["calibration_slope"])
    metrics = json.loads((run.dir / "metrics.json").read_text())
    assert metrics["test_lr"]["calibration_intercept"] == pytest.approx(
        row["calibration_intercept"]
    )
    assert (run.dir / "figures" / "calibration_test_lr.png").exists()


def test_rows_without_a_probability_are_left_out_and_counted(run):
    y, p, _, ids = _split(300, 0)
    p = p.copy()
    p[:40] = np.nan  # e.g. PLCOm2012 for never smokers
    before = p.copy()
    row = evaluate_model(run, "plcom2012", "val", y, p, ids)
    assert row["n"] == 260 and row["n_not_applicable"] == 40
    np.testing.assert_array_equal(p, before)  # not mutated
    with pytest.raises(ValueError, match="no probability"):
        evaluate_model(run, "plcom2012", "val", y, np.full(300, np.nan), ids)


def test_evaluate_all_scores_every_model_on_the_same_patients(run):
    y_val, good_val, noise_val, id_val = _split(200, 1)
    y_test, good_test, noise_test, id_test = _split(250, 2)
    table = evaluate_all(
        run,
        {
            "good": {"val": good_val, "test": good_test},
            "noise": {"val": noise_val, "test": noise_test},
        },
        {"val": y_val, "test": y_test},
        {"val": id_val, "test": id_test},
    )
    assert list(table.columns) == COMPARISON_COLUMNS
    assert table[["split", "model"]].values.tolist() == [
        ["val", "good"],
        ["val", "noise"],
        ["test", "good"],
        ["test", "noise"],
    ]
    assert table.groupby("split")["n"].nunique().eq(1).all()
    by = table.set_index(["split", "model"])["auc"]
    assert by["test", "good"] > by["test", "noise"]
    with pytest.raises(ValueError, match="length"):
        evaluate_all(run, {"good": {"val": good_val[:-1]}}, {"val": y_val}, {"val": id_val})


def test_save_comparison_writes_run_copy_and_report_copy(run, tmp_path):
    y, p, _, ids = _split(200, 3)
    table = pd.DataFrame([evaluate_model(run, "lr", "test", y, p, ids)])
    copy_to = tmp_path / "reports" / "stage1_metrics.csv"
    paths = save_comparison(run, table, copy_to)
    assert paths == [run.dir / COMPARISON_FILE, copy_to]
    saved = pd.read_csv(copy_to)
    assert list(saved.columns) == COMPARISON_COLUMNS
    assert saved.loc[0, "auc"] == pytest.approx(table.loc[0, "auc"], rel=1e-5)
    assert not any(pid in copy_to.read_text() for pid in ids)  # aggregates only
    assert save_comparison(run, table, None) == [run.dir / COMPARISON_FILE]


def test_format_comparison(run):
    y, p, _, ids = _split(200, 4)
    text = format_comparison(pd.DataFrame([evaluate_model(run, "lr", "test", y, p, ids)]))
    assert "auc_95ci" in text and "lr" in text and "calibration_slope" in text
