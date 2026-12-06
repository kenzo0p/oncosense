"""Find the trained Stage 1-3 run that Stage 4 explains, and the files it left behind.

A run is named by its folder (``reports/runs/<stamp>_<run_name>``). ``latest`` picks the
newest run of a stage by its prediction file (``<run>_<stage>.csv``, see
``lungrisk.common.predictions``). From the run Stage 4 reads:

* ``config.yaml``: the exact settings it was trained with (features, preprocessing, ...)
* ``artifacts.json``: ``model_path``
* its prediction file: which patients it trained on (``oof``) and tested on (``test``),
  and the test probabilities, which the reloaded model must reproduce.

No heavy imports here: used by both the tabular (SHAP) and the CT (torch) processes.
Tests in ``tests/test_explain_runs.py``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from lungrisk.common.cohort_split import load_split
from lungrisk.common.config import ConfigError
from lungrisk.common.predictions import (
    check_against_split,
    latest_predictions,
    load_predictions,
    prediction_path,
    predictions_dir,
    run_name_from_prediction_path,
)

LATEST = "latest"


def explanations_dir(cfg: dict[str, Any]) -> Path:
    """``paths.explanations_dir``: per-patient explanations (gitignored, never reports/)."""
    path = (cfg.get("paths") or {}).get("explanations_dir")
    if not path:
        raise ConfigError(
            "Set paths.explanations_dir (see configs/base.yaml); per-patient explanations "
            "go there, never to reports/"
        )
    return Path(path)


@dataclass(frozen=True)
class StageRun:
    stage: str
    name: str  # run folder name, e.g. 20261206-153000_clinical_baseline
    run_dir: Path
    config: dict[str, Any]  # the stage's own saved config
    artifacts: dict[str, Any]
    model_path: Path
    predictions_path: Path
    predictions: pd.DataFrame = field(repr=False)


def resolve_stage_run(
    cfg: dict[str, Any], stage: str, spec: str | None = LATEST, *, section: str = "explain"
) -> StageRun:
    """Locate a stage's run (``spec``: ``latest`` or a run folder name / path) and check it.

    ``section`` is the config section naming the run (``explain``, ``serving``), for messages.

    Raises if a file is missing, the run used other patient / label columns, or its
    prediction file does not match the shared patient split.
    """
    patient_col, label_col = cfg["data"]["patient_col"], cfg["data"]["label_col"]
    pred_dir = predictions_dir(cfg)
    if spec in (None, LATEST):
        try:
            pred_path = latest_predictions(pred_dir, stage)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"No {stage} run found (no <run>_{stage}.csv in {pred_dir}). Train that "
                f"stage first, or set {section}.{stage}_run to a run folder name."
            ) from exc
        name = run_name_from_prediction_path(pred_path, stage)
    else:
        name = Path(spec).name
        pred_path = prediction_path(pred_dir, name, stage)
    run_dir = Path((cfg.get("paths") or {}).get("reports_dir", "reports")) / "runs" / name
    for path in (run_dir / "config.yaml", run_dir / "artifacts.json", pred_path):
        if not path.is_file():
            raise FileNotFoundError(f"{stage} run {name!r}: {path} not found")

    stage_cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")) or {}
    artifacts = json.loads((run_dir / "artifacts.json").read_text(encoding="utf-8"))
    stage_data = stage_cfg.get("data") or {}
    if (stage_data.get("patient_col"), stage_data.get("label_col")) != (patient_col, label_col):
        raise ValueError(
            f"{stage} run {name!r} used data.patient_col / label_col "
            f"{stage_data.get('patient_col')!r} / {stage_data.get('label_col')!r}, "
            f"this config {patient_col!r} / {label_col!r}"
        )
    model_path = Path(artifacts.get("model_path", ""))
    if not model_path.is_file():
        raise FileNotFoundError(f"{stage} run {name!r}: model file {model_path} not found")

    preds = load_predictions(pred_path, patient_col=patient_col, label_col=label_col)
    split = load_split(cfg["split"]["file"], patient_col=patient_col)
    check_against_split(preds, split, patient_col=patient_col, name=f"{stage} ({pred_path})")
    return StageRun(
        stage=stage,
        name=name,
        run_dir=run_dir,
        config=stage_cfg,
        artifacts=artifacts,
        model_path=model_path,
        predictions_path=pred_path,
        predictions=preds,
    )
