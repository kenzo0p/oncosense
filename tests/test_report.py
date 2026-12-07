"""lungrisk.report (scripts/make_report_figures.py) on synthetic run folders.

The runs here hold made-up aggregate metrics only; no data, predictions or models.
"""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml
from matplotlib.figure import Figure

from lungrisk.report import MANIFEST, make_report, markdown_table, resolve_runs, summary_rows

ROOT = Path(__file__).resolve().parents[1]
PNG = b"\x89PNG\r\n\x1a\n"


def evaluation(auc, n=40):
    return {
        "auc": auc,
        "auc_ci_low": auc - 0.1,
        "auc_ci_high": min(auc + 0.1, 1.0),
        "ci_level": 0.95,
        "brier": 0.2,
        "n": n,
    }


def png(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(1, 1))
    fig.subplots().plot([0, 1], [0, 1])
    fig.savefig(path)


def make_run(root: Path, name: str, stage: str | None, metrics: dict, *, figures=(), files=None):
    run = root / "reports" / "runs" / name
    run.mkdir(parents=True)
    (run / "metrics.json").write_text(json.dumps(metrics))
    for fig in figures:
        png(run / "figures" / fig)
    for fname, text in (files or {}).items():
        (run / fname).write_text(text)
    if stage is not None:  # the prediction file only names the run (header only here)
        pred = root / "predictions" / f"{name}_{stage}.csv"
        pred.parent.mkdir(parents=True, exist_ok=True)
        pred.write_text("patient_id,split,label,prob\n")
    return run


def make_tree(root: Path) -> dict:
    make_run(
        root,
        "20261201-100000_clinical_stage1",
        "clinical",
        {
            "test": evaluation(0.8),
            "cv_oof": evaluation(0.75, 200),
            "test_xgboost": evaluation(0.79),
            "val_xgboost": evaluation(0.7),
        },
        figures=["calibration_test.png"],
        files={"stage1_metrics.csv": "split,model,n,auc_95ci\ntest,xgboost,40,0.79\n"},
    )
    make_run(root, "20261201-110000_ct_baseline", "ct", {"test": evaluation(0.6)})
    for i, name in enumerate(["nodule_a", "nodule_b"]):
        make_run(
            root,
            f"2026120{i + 1}-120000_{name}",
            "ctnodule",
            {"test_patient": evaluation(0.7 + i / 10), "test_nodule": evaluation(0.65, 90)},
            figures=["calibration_test_patient.png"],
        )
    make_run(
        root,
        "20261203-130000_fusion_nodules",
        "fusion",
        {
            "test": evaluation(0.85),
            "auc_difference": {
                "test": {"fusion_minus_ctnodule": {"delta": 0.05, "ci_low": -0.01, "ci_high": 0.1}}
            },
        },
        figures=["calibration_comparison_test.png"],
    )
    shap = {"xgboost": {"explained_run": "r", "mean_abs_shap": {"age": 0.3, "bmi": 0.1}}}
    make_run(root, "20261204-090000_explain", None, {}, figures=["shap_summary_xgboost.png"])
    (root / "reports" / "runs" / "20261204-090000_explain" / "importance.json").write_text(
        json.dumps(shap)
    )
    run = make_run(
        root, "20261204-100000_explain_nodules", None, {}, figures=["gradcam_sanity_spearman.png"]
    )
    (run / "explanations.json").write_text(json.dumps({"nodule": {"n_patches": 4}}))
    return {
        "seed": 1,
        "paths": {
            "reports_dir": str(root / "reports"),
            "predictions_dir": str(root / "predictions"),
        },
    }


def test_tables_and_figures_from_the_newest_runs(tmp_path):
    cfg = make_tree(tmp_path)
    result = make_report(cfg)
    reports = tmp_path / "reports"
    assert result.runs == {
        "clinical": ["20261201-100000_clinical_stage1"],
        "ct": ["20261201-110000_ct_baseline"],
        "ctnodule": ["20261202-120000_nodule_b"],  # the newest of the two
        "fusion": ["20261203-130000_fusion_nodules"],
        "explain_shap": ["20261204-090000_explain"],
        "explain_gradcam_nodule": ["20261204-100000_explain_nodules"],
    }
    assert result.skipped == {}

    summary = pd.read_csv(reports / "tables" / "model_summary.csv")
    assert list(zip(summary["stage"], summary["evaluation"], strict=True)) == [
        ("clinical", "test"),
        ("clinical", "test_xgboost"),
        ("ct", "test"),
        ("ctnodule", "test_patient"),
        ("ctnodule", "test_nodule"),
        ("fusion", "test"),
    ]  # test evaluations only (no validation, no cross-validation)
    row = summary.set_index(["stage", "evaluation"]).loc[("ctnodule", "test_patient")]
    assert row["auc"] == pytest.approx(0.8) and row["auc_ci_low"] == pytest.approx(0.7)
    assert row["n"] == 40 and row["brier"] == pytest.approx(0.2)
    md = (reports / "tables" / "model_summary.md").read_text()
    assert "| fusion | 20261203-130000_fusion_nodules | test | 40 | 0.850 (95% CI " in md
    assert "not for clinical use" in md

    assert (reports / "figures" / "auc_summary.png").read_bytes().startswith(PNG)
    copied = reports / "figures" / "clinical" / "20261201-100000_clinical_stage1"
    assert (copied / "calibration_test.png").read_bytes().startswith(PNG)
    table = reports / "tables" / "clinical_20261201-100000_clinical_stage1_stage1_metrics.csv"
    assert "xgboost" in table.read_text()
    diffs = pd.read_csv(reports / "tables" / "fusion_auc_differences.csv")
    assert diffs.loc[0, "comparison"] == "fusion_minus_ctnodule"
    nodules = pd.read_csv(reports / "tables" / "stage2_all_nodule_runs.csv")
    assert sorted(set(nodules["run"])) == ["20261201-120000_nodule_a", "20261202-120000_nodule_b"]
    shap = pd.read_csv(reports / "tables" / "shap_importance.csv")
    importance = dict(zip(shap["feature"], shap["mean_abs_shap"], strict=True))
    assert importance == {"age": 0.3, "bmi": 0.1}
    assert (reports / "figures" / "explain_gradcam_nodule").is_dir()

    manifest = json.loads((reports / MANIFEST).read_text())
    assert sorted(manifest["files"]) == sorted(str(p.relative_to(reports)) for p in result.files)
    assert all((reports / f).is_file() for f in manifest["files"])
    assert "not for clinical use" in manifest["note"]


def test_no_per_patient_columns_are_written(tmp_path):
    cfg = make_tree(tmp_path)
    result = make_report(cfg)
    for path in result.files:
        if path.suffix == ".csv":
            assert "patient_id" not in path.read_text().splitlines()[0]


def test_pinned_runs_and_skipped_stages(tmp_path):
    cfg = make_tree(tmp_path)
    (tmp_path / "predictions" / "20261203-130000_fusion_nodules_fusion.csv").unlink()
    runs = {"clinical": "latest", "ct": None, "ctnodule": "latest:nodule_a", "fusion": "latest"}
    cfg["report"] = {"runs": runs, "explain": False}
    result = make_report(cfg)
    assert result.runs == {
        "clinical": ["20261201-100000_clinical_stage1"],
        "ctnodule": ["20261201-120000_nodule_a"],
    }
    assert result.skipped["ct"] == "report.runs.ct is null"
    assert "fusion" in result.skipped["fusion"]
    assert not (tmp_path / "reports" / "tables" / "shap_importance.csv").exists()
    named = make_report({**cfg, "report": {"runs": {"ct": ["20261201-110000_ct_baseline"]}}})
    models = {k: v for k, v in named.runs.items() if not k.startswith("explain_")}
    assert models == {"ct": ["20261201-110000_ct_baseline"]}  # stages not listed: not reported


def test_a_rerun_removes_only_what_it_no_longer_makes(tmp_path):
    cfg = make_tree(tmp_path)
    reports = tmp_path / "reports"
    (reports / "notes.txt").write_text("mine")
    make_report(cfg)
    ct_figures = reports / "figures" / "fusion" / "20261203-130000_fusion_nodules"
    assert any(ct_figures.iterdir())
    (tmp_path / "predictions" / "20261203-130000_fusion_nodules_fusion.csv").unlink()
    make_report(cfg)
    assert not any(ct_figures.glob("*.png"))  # fusion is no longer reported
    assert not (reports / "tables" / "fusion_auc_differences.csv").exists()
    assert (reports / "notes.txt").read_text() == "mine"  # not the report's: kept
    assert (reports / "runs").is_dir()


@pytest.mark.parametrize(
    ("report", "error", "match"),
    [
        ({"runs": {"other": "latest"}}, ValueError, "unknown stage"),
        ({"runs": {"clinical": 3}}, ValueError, "not a run name"),
        ({"runs": {"clinical": "20990101-000000_gone"}}, FileNotFoundError, "no metrics.json"),
    ],
)
def test_bad_settings_are_refused(tmp_path, report, error, match):
    cfg = make_tree(tmp_path)
    with pytest.raises(error, match=match):
        make_report({**cfg, "report": report})


def test_summary_rows_and_markdown():
    rows = summary_rows("ct", "r", {"test": evaluation(0.7), "test_x": {"auc": 0.5}, "val": {}})
    assert [r["evaluation"] for r in rows] == ["test"]  # incomplete evaluations are skipped
    table = pd.DataFrame({"a": [1], "b": ["x"]})
    assert markdown_table(table) == "| a | b |\n|---|---|\n| 1 | x |\n"
    with pytest.raises(ValueError, match="not a run name"):
        resolve_runs({}, "ct", [""])


def test_script_runs_without_torch_or_xgboost(tmp_path):
    cfg = make_tree(tmp_path)
    path = tmp_path / "report.yaml"
    path.write_text(yaml.safe_dump(cfg))
    code = (
        "import runpy, sys; sys.argv = ['x', '--config', sys.argv[1]]; "
        "runpy.run_path('scripts/make_report_figures.py', run_name='__main__'); "
        "assert 'torch' not in sys.modules and 'xgboost' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, str(path)], capture_output=True, text=True, cwd=ROOT
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "not for clinical use" in proc.stdout
    assert "ctnodule: 20261202-120000_nodule_b" in proc.stdout
