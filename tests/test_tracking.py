import json

import yaml

from lungrisk.common.tracking import start_run


def make_cfg(tmp_path):
    return {
        "seed": 11,
        "run_name": "unit",
        "paths": {"reports_dir": str(tmp_path / "reports")},
        "evaluation": {"n_bootstrap": 100, "ci_level": 0.95, "calibration_bins": 5},
    }


def test_start_run_snapshots_config_and_env(tmp_path):
    cfg = make_cfg(tmp_path)
    with start_run(cfg) as run:
        assert run.dir.parent == tmp_path / "reports" / "runs"
        assert run.dir.name.endswith("_unit")
        assert yaml.safe_load((run.dir / "config.yaml").read_text()) == cfg
        env = json.loads((run.dir / "env.json").read_text())
        assert env["python"].startswith("3.")
        assert "scikit-learn" in env["packages"]
        assert (run.dir / "run.log").exists()


def test_evaluate_binary_saves_metrics_and_calibration_plot(tmp_path, scores):
    y, p = scores
    with start_run(make_cfg(tmp_path)) as run:
        result = run.evaluate_binary("test", y, p)
    metrics = json.loads((run.dir / "metrics.json").read_text())
    assert metrics["test"]["auc"] == result.auc
    assert {"auc_ci_low", "auc_ci_high", "brier"} <= set(metrics["test"])
    assert (run.dir / "figures" / "calibration_test.png").exists()


def test_save_metrics_merges(tmp_path):
    with start_run(make_cfg(tmp_path)) as run:
        run.save_metrics({"a": 1})
        run.save_metrics({"b": 2.5})
    assert json.loads((run.dir / "metrics.json").read_text()) == {"a": 1, "b": 2.5}


def test_two_runs_same_second_get_distinct_dirs(tmp_path):
    cfg = make_cfg(tmp_path)
    with start_run(cfg) as a, start_run(cfg) as b:
        assert a.dir != b.dir
