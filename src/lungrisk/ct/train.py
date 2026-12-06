"""Train and evaluate the Stage 2 CT model on cached volumes.

    make preprocess-ct   # once per preprocess setting (lung mask, crop, window, resize)
    make train-ct        # = python -m lungrisk.ct.train --config configs/ct.yaml

Protocol (all splits by patient, see CLAUDE.md):

1. Take train / test from the shared patient split (``split.file``, made by
   ``make split``): the same test patients as every other stage.
2. Optional (``train.cv_folds`` >= 2): K-fold CV over the training patients. Each fold
   model trains on the other folds (with its own inner validation split for early
   stopping) and predicts its held-out fold, so every training patient gets an
   out-of-fold prediction (``cv_oof``). Stage 3 fits on these. Costs K extra trainings.
3. Split the training patients into train / validation (``train.val_size``). The
   validation patients are always a subset of the shared training patients.
4. Train with BCE loss; after every epoch compute validation loss. Keep the epoch with
   the lowest validation loss (a proper scoring rule, so calibration is not traded away
   for AUC) and stop early after ``train.early_stopping_patience`` epochs without a gain.
5. Reload the best epoch; evaluate on validation (``val``, optimistic: it chose the
   epoch) and once on the held-out test patients (``test``).

The final model is seeded the same way with or without step 2, so its test predictions
do not depend on ``train.cv_folds``.

Writes AUC with 95% bootstrap CI, Brier and calibration plots, plus ``history.json``
(per-epoch losses) and ``artifacts.json`` to ``reports/runs/<run>/``. The best weights go
to ``models/<run>/model.pt`` (fold models: ``cv_fold<k>.pt``) and per-patient predictions
to ``data/processed/predictions/<run>_ct.csv`` (all gitignored; never in reports/). That
file (format in ``lungrisk.common.predictions``) holds ``oof`` rows for the CV
out-of-fold predictions, or without CV for the validation patients, and ``test`` rows.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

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
from lungrisk.common.seeds import set_global_seed
from lungrisk.common.splits import (
    assert_no_patient_overlap,
    patient_kfold,
    patient_train_test_split,
)
from lungrisk.common.tracking import start_run
from lungrisk.ct.cohort import VOLUME_COL
from lungrisk.ct.data import CTVolumeDataset, load_processed_manifest, make_augment
from lungrisk.ct.model import build_ct_model, check_input_shape

logger = get_logger(__name__)

STAGE = "ct"  # prediction files are <run>_ct.csv


class EarlyStopping:
    """Track the best (lowest) value; ``should_stop`` after ``patience`` steps without a gain."""

    def __init__(self, patience: int, min_delta: float = 0.0) -> None:
        if patience < 1:
            raise ValueError("patience must be >= 1")
        self.patience, self.min_delta = patience, min_delta
        self.best = math.inf
        self.best_step = -1
        self.steps_without_gain = 0
        self._step = -1

    def step(self, value: float) -> bool:
        """Record ``value``; return True if it is a new best."""
        self._step += 1
        if value < self.best - self.min_delta:
            self.best, self.best_step, self.steps_without_gain = value, self._step, 0
            return True
        self.steps_without_gain += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.steps_without_gain >= self.patience


def resolve_device(name: str = "auto") -> torch.device:
    """``auto`` -> CUDA if available, else CPU. ``mps`` (Apple GPU) only when asked for."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("train.device is 'cuda' but CUDA is not available")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("train.device is 'mps' but MPS is not available")
    if name not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"train.device must be auto, cpu, cuda or mps, got {name!r}")
    return torch.device(name)


def cv_fold_count(tcfg: dict[str, Any]) -> int:
    """``train.cv_folds``: 0 / missing = no CV, otherwise an int >= 2."""
    k = tcfg.get("cv_folds") or 0
    if isinstance(k, bool) or not isinstance(k, int) or k == 1 or k < 0:
        raise ValueError(f"train.cv_folds must be 0 (off) or an integer >= 2, got {k!r}")
    return k


@torch.no_grad()
def predict(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return ``(probabilities, labels, mean BCE loss)`` for every item in ``loader``."""
    model.eval()
    loss_fn = nn.BCEWithLogitsLoss(reduction="sum")
    probs, labels, total = [], [], 0.0
    for x, y in loader:
        logits = model(x.to(device)).squeeze(1)
        total += loss_fn(logits, y.to(device)).item()
        probs.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(y.numpy())
    y_all = np.concatenate(labels).astype(int)
    return np.concatenate(probs).astype(float), y_all, total / len(y_all)


@dataclass
class CTTrainResult:
    run_dir: Path
    model_path: Path
    predictions_path: Path
    best_epoch: int
    val_metrics: BinaryMetrics
    test_metrics: BinaryMetrics
    cv_metrics: BinaryMetrics | None  # None unless train.cv_folds >= 2
    history: list[dict[str, Any]]
    # Kept in memory only (for checks); never saved to reports/.
    train_patients: set[Any] = field(repr=False)
    val_patients: set[Any] = field(repr=False)
    test_patients: set[Any] = field(repr=False)


@dataclass
class _Fit:
    model: nn.Module
    history: list[dict[str, Any]]
    best_epoch: int


def _dataset(frame: pd.DataFrame, label_col: str, **kwargs: Any) -> CTVolumeDataset:
    return CTVolumeDataset(frame[VOLUME_COL].tolist(), frame[label_col].tolist(), **kwargs)


def _loader(dataset: CTVolumeDataset, tcfg: dict[str, Any], **kwargs: Any) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=int(tcfg["batch_size"]),
        num_workers=int(tcfg.get("num_workers", 0)),
        **kwargs,
    )


def _eval_loader(frame: pd.DataFrame, cfg: dict[str, Any]) -> DataLoader:
    return _loader(_dataset(frame, cfg["data"]["label_col"]), cfg["train"], shuffle=False)


def _fit(
    cfg: dict[str, Any],
    train: pd.DataFrame,
    val: pd.DataFrame,
    *,
    device: torch.device,
    model_path: Path,
    seed: int,
    tag: str = "",
) -> _Fit:
    """Train on ``train``, early-stop on ``val`` loss; return the reloaded best epoch.

    Re-seeds first, so a fit depends only on its own data and ``seed``, not on any fit
    that ran before it in this process.
    """
    tcfg, label_col = cfg["train"], cfg["data"]["label_col"]
    set_global_seed(seed)
    model = build_ct_model(cfg["model"])
    check_input_shape(model, cfg["preprocess"]["output_shape"])
    model.to(device)

    train_ds = _dataset(train, label_col, augment=make_augment(cfg.get("augment")), seed=seed)
    train_loader = _loader(
        train_ds,
        tcfg,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        drop_last=len(train_ds) > int(tcfg["batch_size"]),  # avoid 1-sample BatchNorm batches
    )
    val_loader = _eval_loader(val, cfg)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg.get("weight_decay", 0.0)),
    )
    loss_fn = nn.BCEWithLogitsLoss()
    stopper = EarlyStopping(int(tcfg["early_stopping_patience"]))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []

    for epoch in range(int(tcfg["epochs"])):
        train_ds.set_epoch(epoch)
        model.train()
        total, seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x).squeeze(1), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
            seen += len(y)

        val_prob, val_y, val_loss = predict(model, val_loader, device)
        val_auc = roc_auc_score(val_y, val_prob) if len(set(val_y)) == 2 else None
        history.append(
            {
                "epoch": epoch,
                "train_loss": total / max(seen, 1),
                "val_loss": val_loss,
                "val_auc": val_auc,
            }
        )
        improved = stopper.step(val_loss)
        if improved:
            torch.save(model.state_dict(), model_path)
        logger.info(
            "%sepoch %d: train_loss %.4f val_loss %.4f val_auc %s%s",
            tag,
            epoch,
            history[-1]["train_loss"],
            val_loss,
            "n/a" if val_auc is None else f"{val_auc:.3f}",
            " (best)" if improved else "",
        )
        if stopper.should_stop:
            logger.info("%sEarly stopping after epoch %d", tag, epoch)
            break

    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    return _Fit(model=model, history=history, best_epoch=stopper.best_step)


def train_ct(cfg: dict[str, Any]) -> CTTrainResult:
    data, tcfg = cfg["data"], cfg["train"]
    patient_col, label_col = data["patient_col"], data["label_col"]
    seed = cfg["seed"]
    cv_folds = cv_fold_count(tcfg)
    pred_dir = predictions_dir(cfg)
    manifest = load_processed_manifest(cfg)
    stratify = label_col if cfg["split"].get("stratify", True) else None
    # Before start_run, so a missing / incomplete split does not leave an empty run folder.
    train_all, test = apply_split(
        manifest, load_split(cfg["split"]["file"], patient_col=patient_col), patient_col=patient_col
    )
    train_all = train_all.reset_index(drop=True)

    with start_run(cfg) as run:  # seeds Python / NumPy / torch
        device = resolve_device(tcfg.get("device", "auto"))
        models_dir = Path(cfg["paths"].get("models_dir", "models")) / run.dir.name

        cv_metrics, cv_history, oof = None, [], None
        if cv_folds:
            oof = np.full(len(train_all), np.nan)
            folds = patient_kfold(
                train_all, patient_col=patient_col, n_splits=cv_folds, seed=seed, label_col=stratify
            )
            for k, (fit_idx, held_idx) in enumerate(folds):
                fold_seed = seed + 1 + k  # the final model below uses `seed`
                held = train_all.iloc[held_idx]
                fold_train, fold_val = patient_train_test_split(
                    train_all.iloc[fit_idx],
                    patient_col=patient_col,
                    test_size=tcfg["val_size"],
                    seed=fold_seed,
                    label_col=stratify,
                )
                assert_no_patient_overlap(fold_train, fold_val, held, patient_col=patient_col)
                logger.info(
                    "CV fold %d/%d: %d train, %d val, %d held-out patients",
                    k + 1,
                    cv_folds,
                    len(fold_train),
                    len(fold_val),
                    len(held),
                )
                fit = _fit(
                    cfg,
                    fold_train,
                    fold_val,
                    device=device,
                    model_path=models_dir / f"cv_fold{k}.pt",
                    seed=fold_seed,
                    tag=f"fold {k}: ",
                )
                oof[held_idx], _, _ = predict(fit.model, _eval_loader(held, cfg), device)
                cv_history.append({"fold": k, "best_epoch": fit.best_epoch, "epochs": fit.history})
            if np.isnan(oof).any():
                raise RuntimeError("Some training patients received no out-of-fold prediction")
            cv_metrics = run.evaluate_binary(
                "cv_oof", train_all[label_col].to_numpy(), oof, groups=train_all[patient_col]
            )

        train, val = patient_train_test_split(
            train_all,
            patient_col=patient_col,
            test_size=tcfg["val_size"],
            seed=seed,
            label_col=stratify,
        )
        logger.info(
            "Patients: %d train, %d val, %d test (positives %d / %d / %d)",
            len(train),
            len(val),
            len(test),
            int(train[label_col].sum()),
            int(val[label_col].sum()),
            int(test[label_col].sum()),
        )
        model_path = models_dir / "model.pt"
        fit = _fit(cfg, train, val, device=device, model_path=model_path, seed=seed)
        val_prob, val_y, _ = predict(fit.model, _eval_loader(val, cfg), device)
        test_prob, test_y, _ = predict(fit.model, _eval_loader(test, cfg), device)
        val_metrics = run.evaluate_binary("val", val_y, val_prob, groups=val[patient_col])
        test_metrics = run.evaluate_binary("test", test_y, test_prob, groups=test[patient_col])

        cols = {"patient_col": patient_col, "label_col": label_col}
        if oof is not None:
            oof_part = make_predictions(
                train_all[patient_col], OOF, train_all[label_col], oof, **cols
            )
        else:  # only the validation patients have a prediction from a model not fitted on them
            oof_part = make_predictions(val[patient_col], OOF, val_y, val_prob, **cols)
        predictions_path = save_predictions(
            pd.concat(
                [oof_part, make_predictions(test[patient_col], TEST, test_y, test_prob, **cols)],
                ignore_index=True,
            ),
            prediction_path(pred_dir, run.dir.name, STAGE),
            **cols,
        )

        history_out: dict[str, Any] = {"epochs": fit.history}
        if cv_folds:
            history_out["cv_folds"] = cv_history
        run.save_metrics(history_out, filename="history.json")
        run.save_metrics(
            {
                "model_path": str(model_path),
                "predictions_path": str(predictions_path),
                "architecture": cfg["model"]["architecture"],
                "best_epoch": fit.best_epoch,
                "epochs_run": len(fit.history),
                "device": str(device),
                "cv_folds": cv_folds,
                "n_train_patients": len(train),
                "n_val_patients": len(val),
                "n_test_patients": len(test),
                "n_oof_patients": len(oof_part),
            },
            filename="artifacts.json",
        )

    return CTTrainResult(
        run_dir=run.dir,
        model_path=model_path,
        predictions_path=predictions_path,
        best_epoch=fit.best_epoch,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        cv_metrics=cv_metrics,
        history=fit.history,
        train_patients=set(train[patient_col]),
        val_patients=set(val[patient_col]),
        test_patients=set(test[patient_col]),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the Stage 2 CT model.")
    parser.add_argument("--config", default="configs/ct.yaml", help="YAML config path")
    args = parser.parse_args(argv)

    result = train_ct(load_config(args.config))
    rows = [("Validation", result.val_metrics), ("Test", result.test_metrics)]
    if result.cv_metrics is not None:
        rows.insert(0, ("CV (oof)", result.cv_metrics))
    for name, m in rows:
        print(
            f"{name:10s} AUC {m.auc:.3f} ({m.ci_level:.0%} CI {m.auc_ci_low:.3f}-"
            f"{m.auc_ci_high:.3f})  Brier {m.brier:.4f}  n={m.n}"
        )
    print(f"Best epoch: {result.best_epoch}\nRun folder: {result.run_dir}")
    print(f"Predictions: {result.predictions_path}")


if __name__ == "__main__":
    main()
