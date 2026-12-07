"""Train and evaluate the Stage 3 fusion model (clinical + CT) by late-fusion stacking.

    make train-fusion          # = python -m lungrisk.fusion.train --config configs/fusion.yaml
    make train-fusion-nodules  # clinical risk (LUNA25 age, sex) + CT nodule score

Inputs are the per-patient prediction files of the earlier stages (``fusion.inputs``:
``latest``, ``latest:<run name>`` or a path; format in ``lungrisk.common.predictions``),
e.g. the Stage 1 clinical risk and the Stage 2 patient score (highest nodule
probability). Protocol (all splits by patient, see CLAUDE.md):

1. Load each input and check it against the shared patient split: ``oof`` rows must be
   training patients and ``test`` rows test patients, else the run is refused.
2. Keep the patients present in every input (inner join); labels must agree. Fusion is
   fitted only on the ``oof`` rows (predictions from models not fitted on that patient).
3. With ``fusion.calibration``: hold out ``val_size`` of those patients (by patient,
   stratified) as the validation split; the rest fit the stacker.
4. Stacker: logistic regression on ``logit(prob)`` of each input. K-fold CV within its
   fitting patients (``cv_oof``), next to each input alone on the same patients
   (``cv_oof_<stage>_only``); then refit on all of them.
5. Recalibration (``fusion.calibration``; ``lungrisk.fusion.calibration``): Platt scaling
   and isotonic regression of the stacker on the validation patients, compared by their
   cross-validated Brier score there; the lowest is refitted on all of them. Validation
   metrics (``val``) use the out-of-fold recalibrated probabilities.
6. One evaluation on the shared test patients: the fused model (``test``), the stacker
   before recalibration (``test_fusion_uncalibrated``) and each input alone on exactly the
   same patients (``test_<stage>_only``). Paired bootstrap CIs for AUC(fused) - AUC(input)
   in ``metrics.json`` under ``auc_difference``.

Every evaluation has AUC with a 95% bootstrap CI, Brier and a calibration plot; one table
compares clinical only, CT only and fused on validation and test (``stage3_metrics.csv``
in the run folder, and a copy at ``evaluation.comparison_csv``), with an overlaid
calibration plot per split (``figures/calibration_comparison_<split>.png``). Also
``artifacts.json`` (input files, coefficients, recalibration, counts). The fitted model
goes to ``models/<run>/fusion.joblib``, one per horizon (``fusion.horizon_years``; see
``lungrisk.fusion.horizons``), and per-patient predictions to
``data/processed/predictions/<run>_fusion.csv`` (gitignored; never in reports/).

Tabular only: this module must not import torch or xgboost (see CLAUDE.md).
"""

from __future__ import annotations

import argparse
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from lungrisk.common.cohort_split import load_split
from lungrisk.common.config import load_config
from lungrisk.common.log import get_logger
from lungrisk.common.metrics import (
    AUCDifference,
    BinaryMetrics,
    bootstrap_auc_difference,
    calibration_slope_intercept,
    plot_calibration_comparison,
)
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
from lungrisk.common.splits import (
    assert_no_patient_overlap,
    patient_kfold,
    patient_train_test_split,
)
from lungrisk.common.tracking import Run, start_run
from lungrisk.fusion.calibration import (
    DEFAULT_METHODS,
    CalibrationChoice,
    base_estimator,
    check_methods,
    recalibrate_probabilities,
    select_calibration,
)
from lungrisk.fusion.horizons import FusionRiskModel, check_horizon
from lungrisk.fusion.stacking import build_meta_model, combine_predictions, prob_column

logger = get_logger(__name__)

STAGE = "fusion"  # prediction files are <run>_fusion.csv
SUPPORTED_STRATEGIES = ("late",)
LATEST = "latest"
FUSED, UNCALIBRATED = "fusion", "fusion_uncalibrated"  # model names in the table
VAL, CV_OOF = "val", "cv_oof"
COMPARISON_FILE = "stage3_metrics.csv"
COMPARISON_COLUMNS = [
    "model",
    "split",
    "n",
    "n_positive",
    "auc",
    "auc_ci_low",
    "auc_ci_high",
    "ci_level",
    "brier",
    "calibration_slope",
    "calibration_intercept",
    "fusion_auc_gain",  # AUC(fused) - AUC(this model), same patients (inputs only)
    "fusion_auc_gain_ci_low",
    "fusion_auc_gain_ci_high",
]


@dataclass
class FusionTrainResult:
    run_dir: Path
    model_path: Path
    predictions_path: Path
    input_paths: dict[str, Path]
    cv_metrics: BinaryMetrics  # stacker, K-fold CV within its fitting patients
    test_metrics: BinaryMetrics  # the fused model (recalibrated if configured)
    input_test_metrics: dict[str, BinaryMetrics]  # each input alone, same test patients
    test_auc_differences: dict[str, AUCDifference]  # fused minus each input, on test
    coefficients: dict[str, float]  # of the stacker, before recalibration
    comparison: pd.DataFrame  # one row per model and split (aggregates)
    horizon_years: int
    risk_model: FusionRiskModel  # {years: probability}
    calibration: CalibrationChoice | None
    val_metrics: BinaryMetrics | None  # the fused model on the validation split
    # Kept in memory only (for checks); never saved to reports/.
    train_patients: set[Any] = field(repr=False)  # every patient fusion was fitted on
    test_patients: set[Any] = field(repr=False)
    fit_patients: set[Any] = field(repr=False, default_factory=set)  # fitted the stacker
    val_patients: set[Any] = field(repr=False, default_factory=set)  # recalibrated it


def resolve_inputs(cfg: dict[str, Any]) -> dict[str, Path]:
    """``fusion.inputs`` -> ``{stage: prediction file}``: ``latest`` (newest file of that
    stage), ``latest:<run name>`` (newest of runs with that name) or a file path."""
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
        elif str(spec).startswith(LATEST + ":"):
            run_name = str(spec).split(":", 1)[1]
            if not run_name:
                raise ValueError(f"fusion.inputs.{stage}: name the run after 'latest:'")
            paths[stage] = latest_predictions(pred_dir, stage, run_name=run_name)
        else:
            paths[stage] = Path(spec)
            if not paths[stage].is_file():
                raise FileNotFoundError(f"fusion.inputs.{stage}: no file at {spec}")
    return paths


def calibration_settings(cfg: dict[str, Any]) -> dict[str, Any] | None:
    """``fusion.calibration`` checked, or None (no recalibration)."""
    cal = (cfg.get("fusion") or {}).get("calibration")
    if not cal:
        return None
    val_size = float(cal.get("val_size", 0.5))
    if not 0 < val_size < 1:
        raise ValueError("fusion.calibration.val_size must be between 0 and 1")
    cv_folds = int(cal.get("cv_folds", 5))
    if cv_folds < 2:
        raise ValueError("fusion.calibration.cv_folds must be >= 2")
    return {
        "val_size": val_size,
        "methods": check_methods(cal.get("methods", DEFAULT_METHODS)),
        "cv_folds": cv_folds,
    }


def _differences(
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


def _metrics_key(split: str, model: str, stages: list[str]) -> str:
    """The metrics.json key of a model on a split (the names the API reads)."""
    if model == FUSED:
        return split
    if model in stages:
        return f"{split}_{model}_only"
    return f"{split}_{model}"


def _stacker_cv(
    frame: pd.DataFrame, features: list[str], model_cfg: dict[str, Any], *, cfg: dict[str, Any]
) -> np.ndarray:
    """Out-of-fold stacker probabilities by patient-grouped K-fold CV over ``frame``."""
    patient_col, label_col = cfg["data"]["patient_col"], cfg["data"]["label_col"]
    y = frame[label_col].to_numpy()
    oof = np.full(len(frame), np.nan)
    folds = patient_kfold(
        frame,
        patient_col=patient_col,
        n_splits=cfg["cv"]["n_splits"],
        seed=cfg["seed"],
        label_col=label_col,
    )
    for tr_idx, va_idx in folds:
        fold = build_meta_model(model_cfg, seed=cfg["seed"])
        fold.fit(frame.iloc[tr_idx][features], y[tr_idx])
        oof[va_idx] = fold.predict_proba(frame.iloc[va_idx][features])[:, 1]
    if np.isnan(oof).any():
        raise RuntimeError("Some patients received no out-of-fold stacker prediction")
    return oof


def comparison_row(
    model: str,
    split: str,
    y: np.ndarray,
    p: np.ndarray,
    metrics: BinaryMetrics,
    gain: AUCDifference | None = None,
) -> dict[str, Any]:
    cal = calibration_slope_intercept(y, p)
    return {
        "model": model,
        "split": split,
        "n": metrics.n,
        "n_positive": int(np.sum(y)),
        "auc": metrics.auc,
        "auc_ci_low": metrics.auc_ci_low,
        "auc_ci_high": metrics.auc_ci_high,
        "ci_level": metrics.ci_level,
        "brier": metrics.brier,
        "calibration_slope": cal.slope,
        "calibration_intercept": cal.intercept,
        "fusion_auc_gain": gain.delta if gain else np.nan,
        "fusion_auc_gain_ci_low": gain.ci_low if gain else np.nan,
        "fusion_auc_gain_ci_high": gain.ci_high if gain else np.nan,
    }


def format_comparison(table: pd.DataFrame) -> str:
    """Compact text version of the comparison table for the console."""
    shown = table.assign(
        auc_95ci=[
            f"{a:.3f} ({lo:.3f}-{hi:.3f})"
            for a, lo, hi in zip(
                table["auc"], table["auc_ci_low"], table["auc_ci_high"], strict=True
            )
        ],
        fused_gain=[
            "" if np.isnan(g) else f"{g:+.3f} ({lo:+.3f} to {hi:+.3f})"
            for g, lo, hi in zip(
                table["fusion_auc_gain"],
                table["fusion_auc_gain_ci_low"],
                table["fusion_auc_gain_ci_high"],
                strict=True,
            )
        ],
    )[["split", "model", "n", "auc_95ci", "brier", "calibration_slope", "fused_gain"]]
    return shown.to_string(index=False, float_format=lambda v: f"{v:.4f}")


def train_fusion(cfg: dict[str, Any]) -> FusionTrainResult:
    data = cfg["data"]
    patient_col, label_col = data["patient_col"], data["label_col"]
    cols = {"patient_col": patient_col, "label_col": label_col}
    seed = cfg["seed"]
    fcfg = cfg.get("fusion") or {}
    strategy = fcfg.get("strategy", "late")
    if strategy not in SUPPORTED_STRATEGIES:
        raise ValueError(f"fusion.strategy {strategy!r} is not supported; use 'late'")
    model_cfg = cfg.get("model") or {}
    build_meta_model(model_cfg, seed=seed)  # fail early on a bad model config
    horizon = check_horizon(fcfg.get("horizon_years"))
    calib = calibration_settings(cfg)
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
    dev = wide[wide[SPLIT_COL] == OOF].reset_index(drop=True)
    test = wide[wide[SPLIT_COL] == TEST].reset_index(drop=True)
    for name, part in (("training (oof)", dev), ("test", test)):
        if part[label_col].nunique() < 2:
            raise ValueError(
                f"The {len(part)} {name} patients present in every input do not include both "
                "classes; fusion cannot be fitted or evaluated"
            )
    if calib is None:
        fit, val = dev, None
    else:
        fit, val = patient_train_test_split(
            dev,
            patient_col=patient_col,
            test_size=calib["val_size"],
            seed=seed,
            label_col=label_col,
        )
        fit, val = fit.reset_index(drop=True), val.reset_index(drop=True)
        assert_no_patient_overlap(fit, val, test, patient_col=patient_col)
        for name, part in (("stacker-fitting", fit), ("validation", val)):
            if part[label_col].nunique() < 2:
                raise ValueError(
                    f"The {len(part)} {name} patients do not include both classes; change "
                    "fusion.calibration.val_size"
                )
        counts = val[label_col].value_counts()
        if counts.min() < calib["cv_folds"]:
            raise ValueError(
                f"Recalibration CV needs at least cv_folds={calib['cv_folds']} validation "
                f"patients of each class; found {int(counts.get(0, 0))} negative and "
                f"{int(counts.get(1, 0))} positive. Lower fusion.calibration.cv_folds or "
                "raise fusion.calibration.val_size"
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
            len(dev),
            int(dev[label_col].sum()),
            len(test),
            int(test[label_col].sum()),
        )
        if val is not None:
            logger.info(
                "Stacker fitted on %d patients; recalibrated on %d validation patients",
                len(fit),
                len(val),
            )
        most_oof = max(int((f[SPLIT_COL] == OOF).sum()) for f in preds.values())
        if len(dev) < 0.5 * most_oof:
            logger.warning(
                "Only %d training patients have an out-of-sample prediction from every input "
                "(a Stage 2 model without CV only provides its validation patients).",
                len(dev),
            )

        # Stacker: CV within its fitting patients, then refit on all of them.
        oof_fit = _stacker_cv(fit, features, model_cfg, cfg=cfg)
        stacker = build_meta_model(model_cfg, seed=seed).fit(fit[features], fit[label_col])

        choice = None
        if val is not None:
            choice = select_calibration(
                stacker,
                val[features],
                val[label_col].to_numpy(),
                val[patient_col].to_numpy(),
                methods=calib["methods"],
                n_splits=calib["cv_folds"],
                seed=seed,
            )
            model = choice.pipeline
            logger.info(
                "Recalibration: %s (cross-validated Brier %s; uncalibrated %.4f)",
                choice.method,
                ", ".join(f"{m} {b:.4f}" for m, b in choice.cv_brier.items()),
                choice.uncalibrated_brier,
            )
        else:
            model = stacker

        # Probabilities per evaluation split: {split: (frame, {model: probabilities})}.
        evaluations: dict[str, tuple[pd.DataFrame, dict[str, np.ndarray]]] = {
            CV_OOF: (fit, {**{s: fit[prob_column(s)].to_numpy() for s in stages}, FUSED: oof_fit})
        }
        if val is not None:
            evaluations[VAL] = (
                val,
                {
                    **{s: val[prob_column(s)].to_numpy() for s in stages},
                    UNCALIBRATED: stacker.predict_proba(val[features])[:, 1],
                    FUSED: choice.oof,
                },
            )
        test_probs = {s: test[prob_column(s)].to_numpy() for s in stages}
        if val is not None:
            test_probs[UNCALIBRATED] = stacker.predict_proba(test[features])[:, 1]
        test_probs[FUSED] = model.predict_proba(test[features])[:, 1]
        evaluations[TEST] = (test, test_probs)

        metrics: dict[tuple[str, str], BinaryMetrics] = {}
        diffs: dict[str, dict[str, AUCDifference]] = {}
        for split, (frame, probs) in evaluations.items():
            y, g = frame[label_col].to_numpy(), frame[patient_col].to_numpy()
            for name, p in probs.items():
                metrics[(split, name)] = run.evaluate_binary(
                    _metrics_key(split, name, stages), y, p, groups=g
                )
            diffs[split] = _differences(run, y, probs[FUSED], {s: probs[s] for s in stages}, g)
            _log_difference(split, diffs[split])
        run.save_metrics(
            {
                "auc_difference": {
                    split: {f"fusion_minus_{s}": d.to_dict() for s, d in by_stage.items()}
                    for split, by_stage in diffs.items()
                }
            }
        )

        # One table and an overlaid calibration plot per split: inputs alone vs fused.
        table_splits = [VAL, TEST] if val is not None else [CV_OOF, TEST]
        rows = []
        ev = cfg.get("evaluation", {})
        for split in table_splits:
            frame, probs = evaluations[split]
            y = frame[label_col].to_numpy()
            for name, p in probs.items():
                gain = diffs[split].get(name)
                rows.append(comparison_row(name, split, y, p, metrics[(split, name)], gain))
            plot_calibration_comparison(
                {name: (y, p) for name, p in probs.items()},
                run.figures_dir / f"calibration_comparison_{split}.png",
                n_bins=ev.get("calibration_bins", 10),
                title=f"{run.name}: {split}",
            )
        comparison = pd.DataFrame(rows, columns=COMPARISON_COLUMNS)
        comparison.to_csv(run.dir / COMPARISON_FILE, index=False, float_format="%.6g")
        copy_to = ev.get("comparison_csv")
        if copy_to:
            Path(copy_to).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(run.dir / COMPARISON_FILE, copy_to)

        model_path = Path(cfg["paths"].get("models_dir", "models")) / run.dir.name / "fusion.joblib"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_path)
        risk_model = FusionRiskModel(pipelines={horizon: model}, stages=stages)

        # Out-of-sample probabilities of the final model for every patient it was fitted
        # on: stacker-fitting patients from the CV fold models (recalibrated with the
        # validation-fitted map), validation patients from the recalibration CV.
        final_step = model[-1]
        oof_rows = [
            make_predictions(
                fit[patient_col],
                OOF,
                fit[label_col],
                recalibrate_probabilities(final_step, oof_fit),
                **cols,
            )
        ]
        if val is not None:
            oof_rows.append(
                make_predictions(val[patient_col], OOF, val[label_col], choice.oof, **cols)
            )
        predictions_path = save_predictions(
            pd.concat(
                [
                    *oof_rows,
                    make_predictions(
                        test[patient_col], TEST, test[label_col], test_probs[FUSED], **cols
                    ),
                ],
                ignore_index=True,
            ),
            prediction_path(pred_dir, run.dir.name, STAGE),
            **cols,
        )

        lr = base_estimator(stacker.named_steps["model"])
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
                "calibration": None if choice is None else choice.to_dict(),
                "horizon_years": horizon,
                "horizons": {str(horizon): str(model_path)},
                "n_train_patients": len(dev),
                "n_fit_patients": len(fit),
                "n_val_patients": 0 if val is None else len(val),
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
        logger.info("Saved fusion model (%d-year horizon) to %s", horizon, model_path)

    return FusionTrainResult(
        run_dir=run.dir,
        model_path=model_path,
        predictions_path=predictions_path,
        input_paths=input_paths,
        cv_metrics=metrics[(CV_OOF, FUSED)],
        test_metrics=metrics[(TEST, FUSED)],
        input_test_metrics={s: metrics[(TEST, s)] for s in stages},
        test_auc_differences=diffs[TEST],
        coefficients=coefficients,
        comparison=comparison,
        horizon_years=horizon,
        risk_model=risk_model,
        calibration=choice,
        val_metrics=None if val is None else metrics[(VAL, FUSED)],
        train_patients=set(dev[patient_col]),
        test_patients=set(test[patient_col]),
        fit_patients=set(fit[patient_col]),
        val_patients=set() if val is None else set(val[patient_col]),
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
    print(format_comparison(result.comparison))
    print(f"\n{'CV (oof)':17s} {_fmt(result.cv_metrics)}")
    print(f"{'Test: fusion':17s} {_fmt(result.test_metrics)}")
    for stage, m in result.input_test_metrics.items():
        d = result.test_auc_differences[stage]
        print(
            f"{'Test: ' + stage + ' only':17s} {_fmt(m)}  fusion - {stage}: {d.delta:+.3f} "
            f"({d.ci_level:.0%} CI {d.ci_low:+.3f} to {d.ci_high:+.3f})"
        )
    if result.calibration is not None:
        c = result.calibration
        briers = ", ".join(f"{m} {b:.4f}" for m, b in c.cv_brier.items())
        print(f"Recalibration: {c.method} (cross-validated Brier: {briers})")
    print(f"Horizon: {result.horizon_years} year(s)")
    print(f"Run folder:  {result.run_dir}\nModel:       {result.model_path}")
    print(f"Predictions: {result.predictions_path}")


if __name__ == "__main__":
    main()
