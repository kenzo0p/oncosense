"""`synthetic_reason` (lungrisk.serving.model_metrics): which served runs come from
synthetic data, so the dashboard marks their metrics as a pipeline test. Made-up run
folders under tmp_path only."""

import json

import yaml

from lungrisk.serving.model_metrics import SYNTHETIC_COHORT, SYNTHETIC_DEMO, synthetic_reason


def write_run(root, name, config, inputs=None):
    run_dir = root / "reports" / "runs" / name
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    if inputs is not None:
        (run_dir / "artifacts.json").write_text(json.dumps({"inputs": inputs}), encoding="utf-8")
    return run_dir


def test_synthetic_cohort_and_demo_runs(tmp_path):
    cohort = {"data": {"source": "synthetic"}}
    assert synthetic_reason(cohort, tmp_path) == SYNTHETIC_COHORT
    demo = {"data": {"source": "table"}, "paths": {"reports_dir": "data/demo/reports"}}
    assert synthetic_reason(demo, tmp_path) == SYNTHETIC_DEMO


def test_a_run_on_real_data_is_not_flagged(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = {"data": {"source": "table"}, "paths": {"reports_dir": "reports"}}
    run_dir = write_run(tmp_path, "20260101-000000_clinical_nlst", config)
    assert synthetic_reason(config, run_dir) is None
    assert synthetic_reason({}, run_dir) is None  # no data or paths section


def test_fusion_is_flagged_through_its_input_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = {"reports_dir": "reports"}
    write_run(tmp_path, "r1_clinical", {"data": {"source": "synthetic"}, "paths": paths})
    write_run(tmp_path, "r2_ct", {"data": {"source": "table"}, "paths": paths})
    fusion_config = {"data": {}, "paths": paths}
    fusion = write_run(
        tmp_path,
        "r3_fusion",
        fusion_config,
        inputs={
            "ct": "data/processed/predictions/r2_ct_ct.csv",
            "clinical": "data/processed/predictions/r1_clinical_clinical.csv",
        },
    )
    reason = synthetic_reason(fusion_config, fusion)
    assert reason is not None
    assert reason.startswith("Built on clinical predictions") and SYNTHETIC_COHORT in reason


def test_fusion_on_real_or_missing_inputs_is_not_flagged(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = {"reports_dir": "reports"}
    write_run(tmp_path, "r2_ct", {"data": {"source": "table"}, "paths": paths})
    config = {"paths": paths}
    fusion = write_run(
        tmp_path,
        "r3_fusion",
        config,
        inputs={"ct": "p/r2_ct_ct.csv", "clinical": "p/gone_clinical.csv", "odd": "p/x.csv"},
    )
    assert synthetic_reason(config, fusion) is None
    (fusion / "artifacts.json").write_text("not json", encoding="utf-8")
    assert synthetic_reason(config, fusion) is None


def test_config_is_not_modified(tmp_path):
    config = {"data": {"source": "synthetic"}, "paths": {"reports_dir": "x"}}
    before = json.dumps(config, sort_keys=True)
    synthetic_reason(config, tmp_path)
    assert json.dumps(config, sort_keys=True) == before
