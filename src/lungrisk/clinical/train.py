"""Train and evaluate the Stage 1 clinical risk models, compared with PLCOm2012.

    python -m lungrisk.clinical.train --config configs/clinical.yaml   # or: make train-clinical

Protocol (all splits by patient, see CLAUDE.md):

1. Load the table named by the config's data source and map it to the schema
   (``lungrisk.clinical.data.load_source_table``): a new dataset needs config only.
2. Test patients from the shared split file (``split.file``, ``make split``;
   ``split.test_size`` = 15%). Validation patients (``split.val_size`` of all patients,
   15%) are taken from the training patients, stratified by label: 70 / 15 / 15.
3. Fit every model in ``models:`` (logistic regression, XGBoost, MLP) on the training
   patients, with ``class_weight`` sample weights (no resampling). With ``recalibrate:
   sigmoid``, add a Platt-recalibrated copy of each, fitted on the validation patients.
4. Evaluate every model and PLCOm2012 on the validation and test patients
   (``lungrisk.clinical.evaluate``): AUC with bootstrap CI, Brier, calibration plot,
   calibration slope / intercept; one comparison table, ``reports/stage1_metrics.csv``.
5. The primary model (``primary_model``; ``auto`` = best validation AUC among the models
   Stage 4 can explain) is saved to ``models/<run>/model.joblib``. Stage 3 needs a
   prediction for every training patient from a model not fitted on them: K-fold CV over
   the training + validation patients gives those (``cv_oof``; a recalibrated primary
   applies its validation-fitted recalibration to the fold models). Its test predictions
   are those of the saved model. Written to ``data/processed/predictions/<run>_clinical.csv``
   (gitignored). The other fitted models go to ``models/<run>/<name>.joblib``.

Patient IDs are never written to ``reports/``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from lungrisk.clinical.data import load_source_table, prepare_clinical_frame
from lungrisk.clinical.evaluate import (
    PLCOM2012,
    evaluate_all,
    format_comparison,
    save_comparison,
)
from lungrisk.clinical.model import (
    RECALIBRATED_SUFFIX,
    PlattCalibrated,
    build_pipeline,
    fit_pipeline,
    margin,
    model_specs,
    recalibrate,
    sample_weights,
)
from lungrisk.clinical.plco import PLCOm2012
from lungrisk.common.cohort_split import apply_split, load_split
from lungrisk.common.config import load_config
from lungrisk.common.log import get_logger
from lungrisk.common.metrics import BinaryMetrics
from lungrisk.common.predictions import (
    OOF,
    TEST,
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
from lungrisk.common.tracking import start_run

logger = get_logger(__name__)

STAGE = "clinical"  # prediction files are <run>_clinical.csv
EXPLAINABLE = ("logistic_regression", "xgboost")  # final estimators Stage 4 SHAP supports
RECALIBRATION = (None, "sigmoid")
VAL, TEST_SPLIT = "val", "test"


@dataclass
class ClinicalTrainResult:
    run_dir: Path
    model_path: Path
    predictions_path: Path
    primary_model: str
    cv_metrics: BinaryMetrics  # primary model, out-of-fold over training + validation
    test_metrics: BinaryMetrics  # primary model on the test patients
    comparison: pd.DataFrame  # every model and PLCOm2012, validation and test
    # Kept in memory only (for checks); never saved to reports/.
    train_patients: set[Any] = field(repr=False)  # training + validation (Stage 3 "oof")
    val_patients: set[Any] = field(repr=False)
    test_patients: set[Any] = field(repr=False)


def _settings(cfg: dict[str, Any]) -> dict[str, Any]:
    """Check the protocol settings before anything is read or written."""
    specs = model_specs(cfg)
    class_weight = cfg.get("class_weight")
    sample_weights(np.array([0, 1]), class_weight)  # validates the value
    recal = cfg.get("recalibrate")
    if recal not in RECALIBRATION:
        raise ValueError(f"recalibrate must be one of {RECALIBRATION}, got {recal!r}")
    val_size = cfg["split"].get("val_size")
    if not isinstance(val_size, float | int) or not 0 < val_size < 1:
        raise ValueError("Set split.val_size (fraction of all patients used for validation)")
    primary = cfg.get("primary_model", "auto")
    if primary != "auto":
        base = primary.removesuffix(RECALIBRATED_SUFFIX)
        if base not in specs:
            raise ValueError(f"primary_model {primary!r} is not one of the models {list(specs)}")
        if primary.endswith(RECALIBRATED_SUFFIX) and recal is None:
            raise ValueError(f"primary_model {primary!r} needs `recalibrate` to be set")
        if specs[base]["type"] not in EXPLAINABLE:
            raise ValueError(
                f"primary_model must be one of the types {EXPLAINABLE} (Stage 4 explains "
                f"those); {base!r} is {specs[base]['type']!r}"
            )
    elif not any(s["type"] in EXPLAINABLE for s in specs.values()):
        raise ValueError(f"primary_model 'auto' needs a model of type {EXPLAINABLE}")
    plco_path = (cfg.get("plcom2012") or {}).get("config")
    return {
        "specs": specs,
        "class_weight": class_weight,
        "recalibrate": recal,
        "val_size": float(val_size),
        "primary": primary,
        "plco": PLCOm2012.load(plco_path) if plco_path else None,  # raises until pasted
    }


def choose_primary(primary: str, comparison: pd.DataFrame, specs: dict, recal: str | None) -> str:
    """``auto``: best validation AUC among the explainable model types."""
    if primary != "auto":
        return primary
    candidates = [n for n, s in specs.items() if s["type"] in EXPLAINABLE]
    val = comparison[(comparison["split"] == VAL) & comparison["model"].isin(candidates)]
    best = str(val.sort_values(["auc", "model"], ascending=[False, True])["model"].iloc[0])
    return best + RECALIBRATED_SUFFIX if recal else best


def _split_patients(
    frame: pd.DataFrame, cfg: dict[str, Any], val_size: float
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    patient_col, label_col = cfg["data"]["patient_col"], cfg["data"]["label_col"]
    split = load_split(cfg["split"]["file"], patient_col=patient_col)
    train_all, test = apply_split(frame, split, patient_col=patient_col)
    n_val = round(val_size * (len(train_all) + len(test)))
    if not 0 < n_val < len(train_all):
        raise ValueError(f"split.val_size {val_size} leaves no training or validation patients")
    train, val = patient_train_test_split(
        train_all,
        patient_col=patient_col,
        test_size=n_val / len(train_all),
        seed=cfg["seed"],
        label_col=label_col,
    )
    assert_no_patient_overlap(train, val, test, patient_col=patient_col)
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def _oof_primary(
    cfg: dict[str, Any],
    dev: pd.DataFrame,
    features: list[str],
    spec: dict[str, Any],
    class_weight: str | None,
    calibrated: PlattCalibrated | None,
) -> np.ndarray:
    """Out-of-fold probabilities of the primary model's recipe over ``dev`` patients."""
    patient_col, label_col = cfg["data"]["patient_col"], cfg["data"]["label_col"]
    y = dev[label_col].to_numpy()
    oof = np.full(len(dev), np.nan)
    folds = patient_kfold(
        dev,
        patient_col=patient_col,
        n_splits=cfg["cv"]["n_splits"],
        seed=cfg["seed"],
        label_col=label_col,
    )
    for fold, (tr, va) in enumerate(folds):
        pipe = fit_pipeline(
            build_pipeline(cfg, spec),
            dev.iloc[tr][features],
            y[tr],
            sample_weights(y[tr], class_weight),
        )
        X_va = dev.iloc[va][features]
        if calibrated is None:
            oof[va] = pipe.predict_proba(X_va)[:, 1]
        else:  # the primary's recalibration (fitted on validation) on this fold's model
            lp = margin(pipe.named_steps["model"], pipe.named_steps["preprocess"].transform(X_va))
            oof[va] = 1.0 / (1.0 + np.exp(-(calibrated.intercept_ + calibrated.slope_ * lp)))
        logger.info("CV fold %d done (%d held-out patients)", fold, len(va))
    if np.isnan(oof).any():
        raise RuntimeError("Some training patients received no out-of-fold prediction")
    return oof


def train_clinical(cfg: dict[str, Any], df: pd.DataFrame | None = None) -> ClinicalTrainResult:
    """Run the Stage 1 protocol. ``df`` overrides the configured table (used in tests)."""
    settings = _settings(cfg)
    specs, plco = settings["specs"], settings["plco"]
    data_cfg, feat_cfg = cfg["data"], cfg["features"]
    patient_col, label_col = data_cfg["patient_col"], data_cfg["label_col"]
    numeric = list(feat_cfg.get("numeric") or [])
    categorical = list(feat_cfg.get("categorical") or [])
    features = numeric + categorical
    pred_dir = predictions_dir(cfg)

    table, data_report = load_source_table(cfg, df)
    frame = prepare_clinical_frame(
        table,
        patient_col=patient_col,
        label_col=label_col,
        numeric=numeric,
        categorical=categorical,
        pack_years_from=feat_cfg.get("pack_years_from"),
    )
    # Before start_run, so a missing / incomplete split does not leave an empty run folder.
    train, val, test = _split_patients(frame, cfg, settings["val_size"])
    parts = {VAL: val, TEST_SPLIT: test}
    by_patient = table.set_index(patient_col)

    with start_run(cfg) as run:
        y_train = train[label_col].to_numpy()
        logger.info(
            "Patients: %d train, %d validation, %d test (%d / %d / %d positive)",
            len(train),
            len(val),
            len(test),
            int(y_train.sum()),
            int(val[label_col].sum()),
            int(test[label_col].sum()),
        )
        weights = sample_weights(y_train, settings["class_weight"])
        fitted = {
            name: fit_pipeline(build_pipeline(cfg, spec), train[features], y_train, weights)
            for name, spec in specs.items()
        }
        if settings["recalibrate"]:
            for name in list(fitted):
                fitted[name + RECALIBRATED_SUFFIX] = recalibrate(
                    fitted[name], val[features], val[label_col].to_numpy()
                )
        probs = {
            name: {s: pipe.predict_proba(part[features])[:, 1] for s, part in parts.items()}
            for name, pipe in fitted.items()
        }
        if plco is not None:
            probs[PLCOM2012] = {
                s: plco.probability(by_patient.loc[part[patient_col]]) for s, part in parts.items()
            }
        comparison = evaluate_all(
            run,
            probs,
            outcomes={s: part[label_col].to_numpy() for s, part in parts.items()},
            groups={s: part[patient_col].to_numpy() for s, part in parts.items()},
        )
        primary = choose_primary(settings["primary"], comparison, specs, settings["recalibrate"])
        comparison.insert(1, "primary", comparison["model"] == primary)
        comparison_paths = save_comparison(
            run, comparison, (cfg.get("evaluation") or {}).get("comparison_csv")
        )
        logger.info("Primary model (Stage 3, API, SHAP): %s", primary)

        dev = pd.concat([train, val], ignore_index=True)
        primary_pipe = fitted[primary]
        model_step = primary_pipe.named_steps["model"]
        oof = _oof_primary(
            cfg,
            dev,
            features,
            specs[primary.removesuffix(RECALIBRATED_SUFFIX)],
            settings["class_weight"],
            model_step if isinstance(model_step, PlattCalibrated) else None,
        )
        y_dev, groups_dev = dev[label_col].to_numpy(), dev[patient_col].to_numpy()
        cv_metrics = run.evaluate_binary("cv_oof", y_dev, oof, groups=groups_dev)
        p_test = probs[primary][TEST_SPLIT]
        test_metrics = run.evaluate_binary(
            "test", test[label_col].to_numpy(), p_test, groups=test[patient_col].to_numpy()
        )

        models_dir = Path(cfg.get("paths", {}).get("models_dir", "models")) / run.dir.name
        models_dir.mkdir(parents=True, exist_ok=True)
        model_path = models_dir / "model.joblib"
        joblib.dump(primary_pipe, model_path)
        model_paths = {primary: str(model_path)}
        for name, pipe in fitted.items():
            if name != primary:
                model_paths[name] = str(models_dir / f"{name}.joblib")
                joblib.dump(pipe, model_paths[name])

        cols = {"patient_col": patient_col, "label_col": label_col}
        preds = pd.concat(
            [
                make_predictions(dev[patient_col], OOF, dev[label_col], oof, **cols),
                make_predictions(test[patient_col], TEST, test[label_col], p_test, **cols),
            ],
            ignore_index=True,
        )
        predictions_path = save_predictions(
            preds, prediction_path(pred_dir, run.dir.name, STAGE), **cols
        )
        run.save_metrics({"primary_model": primary, "data": data_report})
        run.save_metrics(
            {
                "model_path": str(model_path),
                "predictions_path": str(predictions_path),
                "model_type": primary,
                "primary_model": primary,
                "model_paths": model_paths,
                "comparison": [str(p) for p in comparison_paths],
                "features": features,
                "data_source": data_cfg.get("source", "table"),
                "n_train_patients": len(train),
                "n_val_patients": len(val),
                "n_test_patients": len(test),
            },
            filename="artifacts.json",
        )
        logger.info("Saved model to %s", model_path)

    return ClinicalTrainResult(
        run_dir=run.dir,
        model_path=model_path,
        predictions_path=predictions_path,
        primary_model=primary,
        cv_metrics=cv_metrics,
        test_metrics=test_metrics,
        comparison=comparison,
        train_patients=set(dev[patient_col]),
        val_patients=set(val[patient_col]),
        test_patients=set(test[patient_col]),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the Stage 1 clinical risk models.")
    parser.add_argument("--config", default="configs/clinical.yaml", help="YAML config path")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    result = train_clinical(cfg)
    if cfg["data"].get("source") == "synthetic":
        print("SYNTHETIC DATA: these results show that the pipeline runs, nothing more.\n")
    print(format_comparison(result.comparison))
    m = result.cv_metrics
    print(
        f"\nPrimary model: {result.primary_model}; out-of-fold AUC {m.auc:.3f} "
        f"({m.ci_level:.0%} CI {m.auc_ci_low:.3f}-{m.auc_ci_high:.3f})"
    )
    print(f"Run folder:  {result.run_dir}\nModel:       {result.model_path}")
    print(f"Predictions: {result.predictions_path}")


if __name__ == "__main__":
    main()
