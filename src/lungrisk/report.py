"""Mid-term report: regenerate every table and figure in ``reports/`` from finished runs.

    make report   # = python scripts/make_report_figures.py --config configs/report.yaml

Reads only what runs saved as aggregates (``reports/runs/<run>/metrics.json``, their
comparison tables and ``figures/``) and the names of the prediction files (to find each
stage's newest run). It never reads data, predictions or models, and evaluates nothing:
every number comes from the run that computed it (AUC with its bootstrap CI, Brier score),
and the calibration plots are the runs' own.

Writes (all aggregates, CLAUDE.md):

* ``reports/tables/model_summary.csv`` / ``.md``: every test evaluation of the reported
  runs (AUC, 95% CI, Brier, n);
* ``reports/tables/``: the runs' comparison tables (Stage 1, 2, 3), the AUC differences
  of the fusion runs, all nodule runs side by side, mean |SHAP| per feature (Stage 4);
* ``reports/figures/auc_summary.png``: test AUC with CI of every row of the summary;
* ``reports/figures/<stage>/<run>/``: the runs' figures (calibration, comparisons,
  SHAP summary, Grad-CAM sanity check);
* ``reports/report_manifest.json``: the source runs and every file written.

Files the previous manifest lists that are not written again are removed; nothing else
in ``reports/`` is touched. Tabular only (no torch, no xgboost). Tests in
``tests/test_report.py``.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from lungrisk import __version__
from lungrisk.common.config import load_config
from lungrisk.common.log import get_logger
from lungrisk.common.predictions import latest_predictions, predictions_dir
from lungrisk.explain.wording import DISCLAIMER

logger = get_logger(__name__)

STAGES = ("clinical", "ct", "ctnodule", "fusion")
LATEST = "latest"
MANIFEST = "report_manifest.json"
# Aggregate tables a run writes into its folder (clinical/evaluate.py, ct/train.py,
# fusion/train.py).
RUN_TABLES = ("stage1_metrics.csv", "stage2_metrics.csv", "stage3_metrics.csv")
EVAL_KEYS = ("auc", "auc_ci_low", "auc_ci_high", "brier", "n")
# Stage 4 runs, by the summary file they write (explain/tabular.py, saliency.py, nodules.py).
EXPLAIN_KINDS = {"shap": "importance.json", "gradcam": "explanations.json"}


@dataclass
class ReportResult:
    reports_dir: Path
    runs: dict[str, list[str]]
    skipped: dict[str, str]
    files: list[Path] = field(default_factory=list)


def _run_dir(reports_dir: Path, name: str) -> Path:
    return reports_dir / "runs" / name


def resolve_runs(cfg: Mapping[str, Any], stage: str, spec: Any) -> list[str]:
    """Run folder names for one stage. ``spec``: ``latest`` (newest prediction file of the
    stage), ``latest:<run_name>``, a run folder name, ``null``, or a list of these."""
    if spec is None:
        return []
    specs = spec if isinstance(spec, list) else [spec]
    out = []
    for s in specs:
        if not isinstance(s, str) or not s:
            raise ValueError(f"report.runs.{stage}: {s!r} is not a run name or 'latest'")
        if s == LATEST or s.startswith(f"{LATEST}:"):
            run_name = s.split(":", 1)[1] if ":" in s else None
            path = latest_predictions(predictions_dir(cfg), stage, run_name=run_name)
            out.append(path.name[: -len(f"_{stage}.csv")])
        else:
            out.append(Path(s).name)
    return list(dict.fromkeys(out))


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def summary_rows(stage: str, run: str, metrics: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One row per test evaluation in a run's metrics.json (keys ``test`` / ``test_*``)."""
    rows = []
    for key, value in metrics.items():
        if not (key == "test" or key.startswith("test_")) or not isinstance(value, Mapping):
            continue
        if not all(k in value for k in EVAL_KEYS):
            continue
        rows.append(
            {
                "stage": stage,
                "run": run,
                "evaluation": key,
                "n": int(value["n"]),
                "auc": float(value["auc"]),
                "auc_ci_low": float(value["auc_ci_low"]),
                "auc_ci_high": float(value["auc_ci_high"]),
                "ci_level": float(value.get("ci_level", 0.95)),
                "brier": float(value["brier"]),
            }
        )
    return rows


def auc_differences(run: str, metrics: Mapping[str, Any]) -> list[dict[str, Any]]:
    """A fusion run's ``auc_difference`` (fusion minus each input, per split) as rows."""
    out = []
    for split, diffs in (metrics.get("auc_difference") or {}).items():
        for name, d in (diffs or {}).items():
            out.append({"run": run, "split": split, "comparison": name, **d})
    return out


def markdown_table(table: pd.DataFrame) -> str:
    """A small pipe table (no extra dependency)."""
    cols = list(table.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in table.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def format_summary(table: pd.DataFrame) -> pd.DataFrame:
    """The summary as it is printed: AUC (95% CI) and Brier to 3 decimals."""
    if table.empty:
        return pd.DataFrame(columns=["stage", "run", "evaluation", "n", "AUC (CI)", "Brier"])
    level = (100 * table["ci_level"]).round().astype(int).astype(str)
    return pd.DataFrame(
        {
            "stage": table["stage"],
            "run": table["run"],
            "evaluation": table["evaluation"],
            "n": table["n"],
            "AUC (CI)": [
                f"{a:.3f} ({lv}% CI {lo:.3f}-{hi:.3f})"
                for a, lo, hi, lv in zip(
                    table["auc"], table["auc_ci_low"], table["auc_ci_high"], level, strict=True
                )
            ],
            "Brier": table["brier"].map(lambda b: f"{b:.3f}"),
        }
    )


def plot_auc_summary(table: pd.DataFrame, path: Path) -> Path:
    """Test AUC with its bootstrap CI for every summary row (a forest plot)."""
    cols = zip(table["stage"], table["evaluation"], table["run"], strict=True)
    labels = [f"{s}: {e} ({r})" for s, e, r in cols]
    y = np.arange(len(table))[::-1]
    fig = Figure(figsize=(8, 0.42 * len(table) + 1.8), layout="constrained")
    ax = fig.subplots()
    err = np.vstack([table["auc"] - table["auc_ci_low"], table["auc_ci_high"] - table["auc"]])
    ax.errorbar(table["auc"], y, xerr=err, fmt="o", color="black", capsize=3)
    ax.axvline(0.5, color="grey", linestyle="--", linewidth=0.8)
    ax.set_yticks(y, labels, fontsize="small")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Test AUC with bootstrap CI (dashed: 0.5, no discrimination)")
    ax.set_title("Held-out test discrimination per stage")
    fig.supxlabel(DISCLAIMER, fontsize="x-small")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    return path


def _copy_figures(src_run: Path, dest: Path) -> list[Path]:
    out = []
    for fig_path in sorted((src_run / "figures").glob("*.png")):
        target = dest / fig_path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(fig_path, target)
        out.append(target)
    return out


def _explain_runs(reports_dir: Path) -> dict[str, list[str]]:
    """The newest Stage 4 run of each kind (``shap``; ``gradcam``: one per summary key,
    ``ct`` / ``nodule``)."""
    newest: dict[str, str] = {}
    runs = sorted(p for p in (reports_dir / "runs").glob("*") if p.is_dir())
    for run in runs:  # sorted by timestamp prefix: later runs replace earlier ones
        if (run / EXPLAIN_KINDS["shap"]).is_file():
            newest["shap"] = run.name
        for key in _read_json(run / EXPLAIN_KINDS["gradcam"]):
            newest[f"gradcam_{key}"] = run.name
    out: dict[str, list[str]] = {}
    for kind, name in newest.items():
        out.setdefault(kind, []).append(name)
    return out


def shap_importance_rows(run: str, importance: Mapping[str, Any]) -> list[dict[str, Any]]:
    out = []
    for model, summary in importance.items():
        for feature, value in (summary.get("mean_abs_shap") or {}).items():
            out.append(
                {
                    "run": run,
                    "model": model,
                    "explained_run": summary.get("explained_run"),
                    "feature": feature,
                    "mean_abs_shap": float(value),
                }
            )
    return out


def _write_table(table: pd.DataFrame, path: Path, files: list[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, float_format="%.6g")
    files.append(path)


def _remove_stale(reports_dir: Path, old: Iterable[str], new: Iterable[Path]) -> None:
    keep = {p.resolve() for p in new}
    root = reports_dir.resolve()
    for rel in old:
        path = (reports_dir / rel).resolve()
        if root in path.parents and path not in keep and path.is_file():
            path.unlink()
            logger.info("Removed %s (no longer produced)", rel)


def make_report(cfg: Mapping[str, Any]) -> ReportResult:
    """Regenerate the report tables and figures (see the module docstring)."""
    reports_dir = Path((cfg.get("paths") or {}).get("reports_dir", "reports"))
    rcfg = cfg.get("report") or {}
    specs = rcfg.get("runs") or {s: LATEST for s in STAGES}
    unknown = sorted(set(specs) - set(STAGES))
    if unknown:
        raise ValueError(f"report.runs: unknown stage(s) {unknown}; known: {list(STAGES)}")
    old_manifest = _read_json(reports_dir / MANIFEST)

    runs: dict[str, list[str]] = {}
    skipped: dict[str, str] = {}
    for stage in STAGES:
        try:
            names = resolve_runs(cfg, stage, specs.get(stage))
        except FileNotFoundError as exc:
            skipped[stage] = str(exc)
            continue
        missing = [n for n in names if not (_run_dir(reports_dir, n) / "metrics.json").is_file()]
        if missing:
            raise FileNotFoundError(f"{stage} run(s) {missing}: no metrics.json in {reports_dir}")
        if names:
            runs[stage] = names
        elif stage in specs:
            skipped[stage] = f"report.runs.{stage} is null"

    files: list[Path] = []
    tables, figures = reports_dir / "tables", reports_dir / "figures"
    summary, diffs = [], []
    for stage, names in runs.items():
        for name in names:
            run_dir = _run_dir(reports_dir, name)
            metrics = _read_json(run_dir / "metrics.json")
            summary += summary_rows(stage, name, metrics)
            if stage == "fusion":
                diffs += auc_differences(name, metrics)
            for table_name in RUN_TABLES:
                if (run_dir / table_name).is_file():
                    target = tables / f"{stage}_{name}_{table_name}"
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(run_dir / table_name, target)
                    files.append(target)
            files += _copy_figures(run_dir, figures / stage / name)

    table = pd.DataFrame(summary)
    _write_table(table, tables / "model_summary.csv", files)
    md = tables / "model_summary.md"
    md.write_text(
        "# Test-set evaluation of the reported runs\n\n"
        f"{markdown_table(format_summary(table))}\n{DISCLAIMER}\n",
        encoding="utf-8",
    )
    files.append(md)
    if not table.empty:
        files.append(plot_auc_summary(table, figures / "auc_summary.png"))
    if diffs:
        _write_table(pd.DataFrame(diffs), tables / "fusion_auc_differences.csv", files)

    # Every nodule run side by side (as the stage2_runs.csv the trainer appends to).
    nodule_rows = []
    pred_dir = predictions_dir(cfg)
    for path in sorted(Path(pred_dir).glob("*_ctnodule.csv")):
        name = path.name[: -len("_ctnodule.csv")]
        metrics = _read_json(_run_dir(reports_dir, name) / "metrics.json")
        nodule_rows += summary_rows("ctnodule", name, metrics)
    if nodule_rows:
        _write_table(pd.DataFrame(nodule_rows), tables / "stage2_all_nodule_runs.csv", files)

    if rcfg.get("explain", True):
        shap_rows = []
        for kind, names in _explain_runs(reports_dir).items():
            for name in names:
                run_dir = _run_dir(reports_dir, name)
                runs.setdefault(f"explain_{kind}", []).append(name)
                files += _copy_figures(run_dir, figures / f"explain_{kind}" / name)
                if kind == "shap":
                    importance = _read_json(run_dir / EXPLAIN_KINDS["shap"])
                    shap_rows += shap_importance_rows(name, importance)
        if shap_rows:
            _write_table(pd.DataFrame(shap_rows), tables / "shap_importance.csv", files)

    files = list(dict.fromkeys(files))
    _remove_stale(reports_dir, old_manifest.get("files") or [], files)
    manifest = {
        "generated_by": "scripts/make_report_figures.py (lungrisk.report)",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "lungrisk_version": __version__,
        "runs": runs,
        "skipped": skipped,
        "files": [str(p.relative_to(reports_dir)) for p in files],
        "note": "Aggregates of saved runs only; no per-patient data. " + DISCLAIMER,
    }
    (reports_dir / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for stage, reason in skipped.items():
        logger.warning("Not reported: %s (%s)", stage, reason)
    return ReportResult(reports_dir=reports_dir, runs=runs, skipped=skipped, files=files)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Regenerate the report tables and figures.")
    parser.add_argument("--config", default="configs/report.yaml")
    args = parser.parse_args(argv)
    result = make_report(load_config(args.config))
    print(f"{len(result.files)} file(s) written under {result.reports_dir}:")
    for stage, names in result.runs.items():
        print(f"  {stage}: {', '.join(names)}")
    for stage, reason in result.skipped.items():
        print(f"  {stage}: skipped ({reason})")
    print(DISCLAIMER)


if __name__ == "__main__":
    main()
