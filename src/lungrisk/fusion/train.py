"""Train and evaluate the Stage 3 fusion model (clinical + CT) by late-fusion stacking.

    make train-fusion   # = python -m lungrisk.fusion.train --config configs/fusion.yaml

Inputs are the per-patient prediction files of the earlier stages (``fusion.inputs``:
``latest`` or a path; format in ``lungrisk.common.predictions``). Protocol (all splits
by patient, see CLAUDE.md):

1. Load each input and check it against the shared patient split: ``oof`` rows must be
   training patients and ``test`` rows test patients, else the run is refused.
2. Keep the patients present in every input (inner join); labels must agree.
3. Meta-model: logistic regression on ``logit(prob)`` of each input, fitted only on the
   ``oof`` rows (predictions from models not fitted on that patient).
4. K-fold CV of the meta-model within those training patients (``cv_oof``), next to each
   input alone on the same patients (``cv_oof_<stage>_only``). Use these for choices.
5. Refit on all of them; evaluate once on the shared test patients: the fusion (``test``)
   and each input alone on exactly the same patients (``test_<stage>_only``).
6. Paired bootstrap CI for AUC(fusion) - AUC(input) on both, in ``metrics.json`` under
   ``auc_difference``.

Writes AUC with 95% bootstrap CI, Brier and a calibration plot for every evaluation, and
``artifacts.json`` (input files, coefficients, counts) to ``reports/runs/<run>/``. The
fitted meta-model goes to ``models/<run>/fusion.joblib`` and per-patient predictions to
``data/processed/predictions/<run>_fusion.csv`` (gitignored; never in reports/).

Tabular only: this module must not import torch or xgboost (see CLAUDE.md).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from lungrisk.common.cohort_split import load_split
from lungrisk.common.config import load_config
from lungrisk.common.log import get_logger
from lungrisk.common.metrics import AUCDifference, BinaryMetrics, bootstrap_auc_difference
from lungrisk.common.predictions import (
    OOF,
    SPLIT_COL,
    TEST,
    check_against_split,
    latest_predictions,
    load_predictions,
    make_predictions,
    prediction_path,
    predictions_dir,
    save_predictions,
)
from lungrisk.common.splits import patient_kfold
from lungrisk.common.tracking import Run, start_run
from lungrisk.fusion.stacking import build_meta_model, combine_predictions, prob_column

logger = get_logger(__name__)

STAGE = "fusion"  # prediction files are <run>_fusion.csv
SUPPORTED_STRATEGIES = ("late",)
LATEST = "latest"


@dataclass
class FusionTrainResult:
    run_dir: Path
    model_path: Path
    predictions_path: Path
    input_paths: dict[str, Path]
    cv_metrics: BinaryMetrics
    test_metrics: BinaryMetrics
    input_test_metrics: dict[str, BinaryMetrics]  # each input alone, same test patients
    test_auc_differences: dict[str, AUCDifference]  # fusion minus each input, on test
    coefficients: dict[str, float]
    # Kept in memory only (for checks); never saved to reports/.
    train_patients: set[Any] = field(repr=False)
    test_patients: set[Any] = field(repr=False)


def resolve_inputs(cfg: dict[str, Any]) -> dict[str, Path]:
    """``fusion.inputs`` -> ``{stage: prediction file}``; ``latest`` finds the newest file."""
    inputs = (cfg.get("fusion") or {}).get("inputs") or {}
    if len(inputs) < 2:
        raise ValueError(
            "fusion.inputs must name at least two stages, e.g. {clinical: latest, ct: latest}"
        )
    if STAGE in inputs:
        raise ValueError("fusion.inputs cannot include the fusion stage itself")
    pred_dir = predictions_dir(cfg)
    paths = {}
    for stage, spec in inputs.items():
        if spec in (None, LATEST):
            paths[stage] = latest_predictions(pred_dir, stage)
        else:
            paths[stage] = Path(spec)
            if not paths[stage].is_file():
                raise FileNotFoundError(f"fusion.inputs.{stage}: no file at {spec}")
    return paths


def _compare(
    run: Run,
    y: np.ndarray,
    fused: np.ndarray,
    singles: dict[str, np.ndarray],
    groups: np.ndarray,
) -> dict[str, AUCDifference]:
    ev = run.config.get("evaluation", {})
    return {
        stage: bootstrap_auc_difference(
            y,
            fused,
            prob,
            seed=run.seed,
            n_bootstrap=ev.get("n_bootstrap", 2000),
            ci_level=ev.get("ci_level", 0.95),
            groups=groups,
        )
        for stage, prob in singles.items()
    }


def _log_difference(split: str, diffs: dict[str, AUCDifference]) -> None:
    for stage, d in diffs.items():
        logger.info(
            "%s: AUC fusion - %s = %+.3f (%.0f%% CI %+.3f to %+.3f)",
            split,
            stage,
            d.delta,
            100 * d.ci_level,
            d.ci_low,
            d.ci_high,
        )


def train_fusion(cfg: dict[str, Any]) -> FusionTrainResult:
    data = cfg["data"]
    patient_col, label_col = data["patient_col"], data["label_col"]
    cols = {"patient_col": patient_col, "label_col": label_col}
    seed = cfg["seed"]
    strategy = (cfg.get("fusion") or {}).get("strategy", "late")
    if strategy not in SUPPORTED_STRATEGIES:
        raise ValueError(f"fusion.strategy {strategy!r} is not supported; use 'late'")
    model_cfg = cfg.get("model") or {}
    build_meta_model(model_cfg, seed=seed)  # fail early on a bad model config
    n_splits = cfg["cv"]["n_splits"]
    pred_dir = predictions_dir(cfg)

    # Everything that can refuse the inputs runs before start_run (no empty run folder).
    input_paths = resolve_inputs(cfg)
    split_table = load_split(cfg["split"]["file"], patient_col=patient_col)
    preds = {}
    for stage, path in input_paths.items():
        frame = load_predictions(path, **cols)
        check_against_split(frame, split_table, patient_col=patient_col, name=f"{stage} ({path})")
        preds[stage] = frame
    wide = combine_predictions(preds, **cols)
    train = wide[wide[SPLIT_COL] == OOF].reset_index(drop=True)
    test = wide[wide[SPLIT_COL] == TEST].reset_index(drop=True)
    for name, part in (("training (oof)", train), ("test", test)):
        if part[label_col].nunique() < 2:
            raise ValueError(
                f"The {len(part)} {name} patients present in every input do not include both "
                "classes; fusion cannot be fitted or evaluated"
            )
    stages = list(input_paths)
    features = [prob_column(s) for s in stages]

    with start_run(cfg) as run:
        for stage, frame in preds.items():
            logger.info(
                "Input %s: %s (%d oof, %d test patients)",
                stage,
                input_paths[stage].name,
                int((frame[SPLIT_COL] == OOF).sum()),
                int((frame[SPLIT_COL] == TEST).sum()),
            )
        logger.info(
            "Patients in every input: %d train (%d positive), %d test (%d positive)",
            len(train),
            int(train[label_col].sum()),
            len(test),
            int(test[label_col].sum()),
        )
        most_oof = max(int((f[SPLIT_COL] == OOF).sum()) for f in preds.values())
        if len(train) < 0.5 * most_oof:
            logger.warning(
                "Only %d training patients have an out-of-sample prediction from every input. "
                "Stage 2 without train.cv_folds only provides its validation patients; set "
                "train.cv_folds in configs/ct.yaml for one per training patient.",
                len(train),
            )

        y_train, g_train = train[label_col].to_numpy(), train[patient_col].to_numpy()
        y_test, g_test = test[label_col].to_numpy(), test[patient_col].to_numpy()

        oof = np.full(len(train), np.nan)
        folds = patient_kfold(
            train,
            patient_col=patient_col,
            n_splits=n_splits,
            seed=seed,
            label_col=label_col,
        )
        for tr_idx, va_idx in folds:
            fold = build_meta_model(model_cfg, seed=seed)
            fold.fit(train.iloc[tr_idx][features], y_train[tr_idx])
            oof[va_idx] = fold.predict_proba(train.iloc[va_idx][features])[:, 1]
        if np.isnan(oof).any():
            raise RuntimeError("Some training patients received no out-of-fold prediction")

        meta = build_meta_model(model_cfg, seed=seed).fit(train[features], y_train)
        p_test = meta.predict_proba(test[features])[:, 1]

        cv_metrics = run.evaluate_binary("cv_oof", y_train, oof, groups=g_train)
        test_metrics = run.evaluate_binary("test", y_test, p_test, groups=g_test)
        input_test_metrics = {}
        for stage in stages:
            col = prob_column(stage)
            run.evaluate_binary(f"cv_oof_{stage}_only", y_train, train[col], groups=g_train)
            input_test_metrics[stage] = run.evaluate_binary(
                f"test_{stage}_only", y_test, test[col], groups=g_test
            )

        cv_diffs = _compare(
            run, y_train, oof, {s: train[prob_column(s)].to_numpy() for s in stages}, g_train
        )
        test_diffs = _compare(
            run, y_test, p_test, {s: test[prob_column(s)].to_numpy() for s in stages}, g_test
        )
        _log_difference("cv_oof", cv_diffs)
        _log_difference("test", test_diffs)
        run.save_metrics(
            {
                "auc_difference": {
                    split: {f"fusion_minus_{s}": d.to_dict() for s, d in diffs.items()}
                    for split, diffs in (("cv_oof", cv_diffs), ("test", test_diffs))
                }
            }
        )

        model_path = Path(cfg["paths"].get("models_dir", "models")) / run.dir.name / "fusion.joblib"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(meta, model_path)
        predictions_path = save_predictions(
            pd.concat(
                [
                    make_predictions(train[patient_col], OOF, y_train, oof, **cols),
                    make_predictions(test[patient_col], TEST, y_test, p_test, **cols),
                ],
                ignore_index=True,
            ),
            prediction_path(pred_dir, run.dir.name, STAGE),
            **cols,
        )

        lr = meta.named_steps["model"]
        coefficients = {
            f"logit({col})": float(c) for col, c in zip(features, lr.coef_[0], strict=True)
        }
        run.save_metrics(
            {
                "strategy": strategy,
                "model_path": str(model_path),
                "predictions_path": str(predictions_path),
                "inputs": {s: str(p) for s, p in input_paths.items()},
                "input_features": features,
                "coefficients": coefficients,
                "intercept": float(lr.intercept_[0]),
                "n_train_patients": len(train),
                "n_test_patients": len(test),
                "input_patients": {
                    s: {
                        OOF: int((f[SPLIT_COL] == OOF).sum()),
                        TEST: int((f[SPLIT_COL] == TEST).sum()),
                    }
                    for s, f in preds.items()
                },
            },
            filename="artifacts.json",
        )
        logger.info("Saved fusion model to %s", model_path)

    return FusionTrainResult(
        run_dir=run.dir,
        model_path=model_path,
        predictions_path=predictions_path,
        input_paths=input_paths,
        cv_metrics=cv_metrics,
        test_metrics=test_metrics,
        input_test_metrics=input_test_metrics,
        test_auc_differences=test_diffs,
        coefficients=coefficients,
        train_patients=set(train[patient_col]),
        test_patients=set(test[patient_col]),
    )


def _fmt(m: BinaryMetrics) -> str:
    return (
        f"AUC {m.auc:.3f} ({m.ci_level:.0%} CI {m.auc_ci_low:.3f}-{m.auc_ci_high:.3f})  "
        f"Brier {m.brier:.4f}  n={m.n}"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the Stage 3 clinical + CT fusion model.")
    parser.add_argument("--config", default="configs/fusion.yaml", help="YAML config path")
    args = parser.parse_args(argv)

    result = train_fusion(load_config(args.config))
    print(f"{'CV (oof)':17s} {_fmt(result.cv_metrics)}")
    print(f"{'Test: fusion':17s} {_fmt(result.test_metrics)}")
    for stage, m in result.input_test_metrics.items():
        d = result.test_auc_differences[stage]
        print(
            f"{'Test: ' + stage + ' only':17s} {_fmt(m)}  fusion - {stage}: {d.delta:+.3f} "
            f"({d.ci_level:.0%} CI {d.ci_low:+.3f} to {d.ci_high:+.3f})"
        )
    print(f"Run folder:  {result.run_dir}\nModel:       {result.model_path}")
    print(f"Predictions: {result.predictions_path}")


if __name__ == "__main__":
    main()
