"""Per-run bookkeeping: every run gets a folder under ``reports/runs/``.

Project rule (CLAUDE.md): fix random seeds and save configs and metrics for every run.

Usage::

    cfg = load_config("configs/clinical.yaml")
    with start_run(cfg) as run:               # seeds RNGs, writes config.yaml + env.json
        ...train...
        run.evaluate_binary("test", y_test, p_test, groups=test_patient_ids)
        # -> metrics.json (AUC + 95% CI, Brier) and figures/calibration_test.png

Layout::

    reports/runs/20261206-153000_clinical_baseline/
        config.yaml   env.json   metrics.json   run.log   figures/
"""

from __future__ import annotations

import json
import logging
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import ArrayLike

from lungrisk.common.config import validate_config
from lungrisk.common.log import add_file_handler, get_logger
from lungrisk.common.metrics import BinaryMetrics, evaluate_binary, plot_calibration
from lungrisk.common.seeds import set_global_seed

TRACKED_PACKAGES = (
    "numpy",
    "pandas",
    "scikit-learn",
    "xgboost",
    "torch",
    "monai",
    "SimpleITK",
    "lungmask",
    "shap",
)

logger = get_logger(__name__)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Not JSON serializable: {type(obj).__name__}")


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def _environment() -> dict[str, Any]:
    versions = {}
    for pkg in TRACKED_PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "git_commit": _git_commit(),
        "packages": versions,
    }


@dataclass
class Run:
    name: str
    dir: Path
    config: dict[str, Any]
    log_handler: logging.Handler | None = field(default=None, repr=False)

    def close(self) -> None:
        """Detach and close this run's log file handler."""
        if self.log_handler is not None:
            logging.getLogger("lungrisk").removeHandler(self.log_handler)
            self.log_handler.close()
            self.log_handler = None

    def __enter__(self) -> Run:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @property
    def figures_dir(self) -> Path:
        return self.dir / "figures"

    @property
    def seed(self) -> int:
        return int(self.config["seed"])

    def save_metrics(self, metrics: dict[str, Any], filename: str = "metrics.json") -> Path:
        """Merge ``metrics`` into ``<run>/metrics.json`` (existing keys are overwritten)."""
        path = self.dir / filename
        current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        current.update(metrics)
        path.write_text(
            json.dumps(current, indent=2, sort_keys=True, default=_json_default) + "\n",
            encoding="utf-8",
        )
        return path

    def evaluate_binary(
        self,
        split_name: str,
        y_true: ArrayLike,
        y_prob: ArrayLike,
        *,
        groups: ArrayLike | None = None,
    ) -> BinaryMetrics:
        """Compute AUC (+CI) and Brier, save them and a calibration plot for this split."""
        ev = self.config.get("evaluation", {})
        result = evaluate_binary(
            y_true,
            y_prob,
            seed=self.seed,
            n_bootstrap=ev.get("n_bootstrap", 2000),
            ci_level=ev.get("ci_level", 0.95),
            groups=groups,
        )
        plot_calibration(
            y_true,
            y_prob,
            self.figures_dir / f"calibration_{split_name}.png",
            n_bins=ev.get("calibration_bins", 10),
            title=f"{self.name}: {split_name}",
        )
        self.save_metrics({split_name: result.to_dict()})
        logger.info(
            "%s AUC %.3f (%.0f%% CI %.3f-%.3f), Brier %.4f, n=%d",
            split_name,
            result.auc,
            100 * result.ci_level,
            result.auc_ci_low,
            result.auc_ci_high,
            result.brier,
            result.n,
        )
        return result


def start_run(
    config: dict[str, Any],
    *,
    name: str | None = None,
    reports_dir: str | Path | None = None,
) -> Run:
    """Create a run folder, seed all RNGs, and snapshot the config and environment."""
    validate_config(config)
    name = name or config.get("run_name", "run")
    root = Path(reports_dir or config.get("paths", {}).get("reports_dir", "reports")) / "runs"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    run_dir = root / f"{stamp}_{name}"
    suffix = 1
    while run_dir.exists():
        run_dir = root / f"{stamp}_{name}_{suffix}"
        suffix += 1
    (run_dir / "figures").mkdir(parents=True)

    set_global_seed(config["seed"])
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (run_dir / "env.json").write_text(json.dumps(_environment(), indent=2) + "\n", encoding="utf-8")
    handler = add_file_handler(run_dir / "run.log")
    logger.info("Started run %s (seed=%d) -> %s", name, config["seed"], run_dir)
    return Run(name=name, dir=run_dir, config=config, log_handler=handler)
