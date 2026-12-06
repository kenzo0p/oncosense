"""Train and evaluate the Stage 1 clinical risk model.

    python -m lungrisk.clinical.train --config configs/clinical.yaml   # or: make train-clinical

Protocol (all splits by patient, see CLAUDE.md):

1. Take train / test from the shared patient split (``split.file``, made by
   ``make split``), so every stage tests on the same patients.
2. K-fold CV *within train*, grouped by patient: pooled out-of-fold predictions are
   evaluated as ``cv_oof``. Use this for model and hyper-parameter choices.
3. Refit on all training patients; evaluate once on the held-out test patients (``test``).
4. Save the fitted pipeline to ``models/<run>/model.joblib`` and per-patient predictions
   (out-of-fold for training patients, final model for test patients) to
   ``data/processed/predictions/<run>_clinical.csv`` (both gitignored), the Stage 3 input
   (format in ``lungrisk.common.predictions``).

Each evaluation writes AUC with 95% bootstrap CI, Brier score and a calibration plot to
``reports/runs/<run>/``. Patient IDs are never written to ``reports/``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from lungrisk.clinical.data import load_clinical_table, prepare_clinical_frame
from lungrisk.clinical.model import build_pipeline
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
from lungrisk.common.splits import patient_kfold
from lungrisk.common.tracking import start_run

logger = get_logger(__name__)

STAGE = "clinical"  # prediction files are <run>_clinical.csv


@dataclass
class ClinicalTrainResult:
    run_dir: Path
    model_path: Path
    predictions_path: Path
    cv_metrics: BinaryMetrics
    test_metrics: BinaryMetrics
    # Kept in memory only (for checks); never saved to reports/.
    train_patients: set[Any] = field(repr=False)
    test_patients: set[Any] = field(repr=False)


def train_clinical(cfg: dict[str, Any], df: pd.DataFrame | None = None) -> ClinicalTrainResult:
    """Run the Stage 1 protocol. ``df`` overrides ``data.clinical_path`` (used in tests)."""
    data_cfg, feat_cfg = cfg["data"], cfg["features"]
    patient_col, label_col = data_cfg["patient_col"], data_cfg["label_col"]
    numeric = list(feat_cfg.get("numeric") or [])
    categorical = list(feat_cfg.get("categorical") or [])
    feature_cols = numeric + categorical
    seed = cfg["seed"]
    pred_dir = predictions_dir(cfg)

    raw = (
        df
        if df is not None
        else load_clinical_table(data_cfg["clinical_path"], patient_col=patient_col)
    )
    frame = prepare_clinical_frame(
        raw,
        patient_col=patient_col,
        label_col=label_col,
        numeric=numeric,
        categorical=categorical,
        pack_years_from=feat_cfg.get("pack_years_from"),
    )
    # Before start_run, so a missing / incomplete split does not leave an empty run folder.
    train, test = apply_split(
        frame, load_split(cfg["split"]["file"], patient_col=patient_col), patient_col=patient_col
    )

    with start_run(cfg) as run:
        train = train.reset_index(drop=True)
        y_train = train[label_col].to_numpy()
        logger.info(
            "Patients: %d train (%d positive), %d test (%d positive)",
            len(train),
            int(y_train.sum()),
            len(test),
            int(test[label_col].sum()),
        )

        oof = np.full(len(train), np.nan)
        folds = patient_kfold(
            train,
            patient_col=patient_col,
            n_splits=cfg["cv"]["n_splits"],
            seed=seed,
            label_col=label_col,
        )
        for fold, (tr_idx, va_idx) in enumerate(folds):
            pipe = build_pipeline(cfg).fit(train.iloc[tr_idx][feature_cols], y_train[tr_idx])
            oof[va_idx] = pipe.predict_proba(train.iloc[va_idx][feature_cols])[:, 1]
            logger.info("CV fold %d done (%d validation patients)", fold, len(va_idx))
        if np.isnan(oof).any():
            raise RuntimeError("Some training patients received no out-of-fold prediction")
        cv_metrics = run.evaluate_binary(
            "cv_oof", y_train, oof, groups=train[patient_col].to_numpy()
        )

        final = build_pipeline(cfg).fit(train[feature_cols], y_train)
        p_test = final.predict_proba(test[feature_cols])[:, 1]
        test_metrics = run.evaluate_binary(
            "test", test[label_col].to_numpy(), p_test, groups=test[patient_col].to_numpy()
        )

        models_dir = Path(cfg.get("paths", {}).get("models_dir", "models"))
        model_path = models_dir / run.dir.name / "model.joblib"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(final, model_path)

        preds = pd.concat(
            [
                make_predictions(
                    train[patient_col],
                    OOF,
                    y_train,
                    oof,
                    patient_col=patient_col,
                    label_col=label_col,
                ),
                make_predictions(
                    test[patient_col],
                    TEST,
                    test[label_col],
                    p_test,
                    patient_col=patient_col,
                    label_col=label_col,
                ),
            ],
            ignore_index=True,
        )
        predictions_path = save_predictions(
            preds,
            prediction_path(pred_dir, run.dir.name, STAGE),
            patient_col=patient_col,
            label_col=label_col,
        )
        run.save_metrics(
            {
                "model_path": str(model_path),
                "predictions_path": str(predictions_path),
                "model_type": cfg["model"]["type"],
                "features": feature_cols,
                "n_train_patients": len(train),
                "n_test_patients": len(test),
            },
            filename="artifacts.json",
        )
        logger.info("Saved model to %s", model_path)

    return ClinicalTrainResult(
        run_dir=run.dir,
        model_path=model_path,
        predictions_path=predictions_path,
        cv_metrics=cv_metrics,
        test_metrics=test_metrics,
        train_patients=set(train[patient_col]),
        test_patients=set(test[patient_col]),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the Stage 1 clinical risk model.")
    parser.add_argument("--config", default="configs/clinical.yaml", help="YAML config path")
    args = parser.parse_args(argv)

    result = train_clinical(load_config(args.config))
    for name, m in (("CV (out-of-fold)", result.cv_metrics), ("Test", result.test_metrics)):
        print(
            f"{name:17s} AUC {m.auc:.3f} "
            f"({m.ci_level:.0%} CI {m.auc_ci_low:.3f}-{m.auc_ci_high:.3f})  "
            f"Brier {m.brier:.4f}  n={m.n}"
        )
    print(f"Run folder:  {result.run_dir}\nModel:       {result.model_path}")
    print(f"Predictions: {result.predictions_path}")


if __name__ == "__main__":
    main()
