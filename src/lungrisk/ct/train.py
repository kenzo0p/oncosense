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

Nodule malignancy (``task: nodule_malignancy``, ``configs/stage2_nodules*.yaml``, after
``make patches``): :func:`train_nodule_model` trains a patch model of
``lungrisk.ct.models`` (3D ResNet-18, or the 2D ImageNet ResNet-18 on three slices) on the
LUNA25 patches with the patient splits of ``splits.json``: weighted BCE or focal loss,
AdamW, warm-up + cosine schedule, mixed precision on CUDA, early stopping on validation
AUC. Metrics per nodule and per patient (highest nodule probability), each with Stage 1's
AUC + CI, Brier and calibration, plus sensitivity at ``evaluation.specificity``; one row
per run is appended to ``evaluation.runs_csv`` (``reports/stage2_runs.csv``).

    make train-nodules      # = python -m lungrisk.ct.train --config configs/stage2_nodules.yaml
    make train-nodules-2d   # configs/stage2_nodules_2d.yaml
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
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
from lungrisk.common.metrics import (
    BinaryMetrics,
    sensitivity_at_specificity,
    sensitivity_specificity,
)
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
from lungrisk.ct.models import (
    build_ct_model,
    build_patch_model,
    check_input_shape,
    check_patch_input,
    patch_dims,
)

logger = get_logger(__name__)

STAGE = "ct"  # prediction files are <run>_ct.csv


class EarlyStopping:
    """Track the best value (lowest with ``mode="min"``, highest with ``"max"``);
    ``should_stop`` after ``patience`` steps without a gain."""

    def __init__(self, patience: int, min_delta: float = 0.0, mode: str = "min") -> None:
        if patience < 1:
            raise ValueError("patience must be >= 1")
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        self.patience, self.min_delta = patience, min_delta
        self.sign = 1.0 if mode == "min" else -1.0
        self.best = math.inf * self.sign
        self.best_step = -1
        self.steps_without_gain = 0
        self._step = -1

    def step(self, value: float) -> bool:
        """Record ``value``; return True if it is a new best."""
        self._step += 1
        if self.sign * value < self.sign * self.best - self.min_delta:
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


# --- nodule malignancy on LUNA25 patches ------------------------------------------------

NODULE_TASK = "nodule_malignancy"
NODULE_STAGE = "ctnodule"  # per-patient prediction files: <run>_ctnodule.csv
LOSSES = ("weighted_bce", "focal", "bce")
LEVELS = ("nodule", "patient")
METRICS_FILE = "stage2_metrics.csv"
_RUN_METRICS = (
    "auc",
    "auc_ci_low",
    "auc_ci_high",
    "brier",
    "calibration_slope",
    "calibration_intercept",
    "sens_at_spec",
    "sens_at_spec_ci_low",
    "sens_at_spec_ci_high",
)


class FocalLoss(nn.Module):
    """Binary focal loss on logits, ``-alpha_t (1 - p_t)^gamma log(p_t)`` averaged over the
    batch (Lin T-Y, Goyal P, Girshick R, He K, Dollar P. Focal Loss for Dense Object
    Detection. ICCV 2017. doi:10.1109/ICCV.2017.324). ``alpha`` weighs the positive
    class (``None``: no weighting); gamma 0 with alpha None is plain BCE."""

    def __init__(self, *, gamma: float, alpha: float | None) -> None:
        super().__init__()
        if gamma < 0:
            raise ValueError("train.focal_gamma must be >= 0")
        if alpha is not None and not 0 <= float(alpha) <= 1:
            raise ValueError("train.focal_alpha must be in [0, 1] or null")
        self.gamma = float(gamma)
        self.alpha = None if alpha is None else float(alpha)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
        p_t = torch.exp(-bce)  # the probability given to the true class
        loss = (1.0 - p_t) ** self.gamma * bce
        if self.alpha is not None:
            loss = loss * (self.alpha * target + (1.0 - self.alpha) * (1.0 - target))
        return loss.mean()


def make_loss(tcfg: dict[str, Any], train_labels: Sequence[int]) -> nn.Module:
    """``train.loss``: ``weighted_bce`` (positive weight = negatives / positives among the
    training patches only), ``focal`` (``focal_gamma``, ``focal_alpha``) or ``bce``."""
    name = tcfg.get("loss", "weighted_bce")
    if name not in LOSSES:
        raise ValueError(f"train.loss must be one of {LOSSES}, got {name!r}")
    if name == "bce":
        return nn.BCEWithLogitsLoss()
    if name == "focal":
        return FocalLoss(gamma=float(tcfg.get("focal_gamma", 2.0)), alpha=tcfg.get("focal_alpha"))
    y = np.asarray(train_labels)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("weighted_bce needs both classes among the training patches")
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / n_pos, dtype=torch.float32))


def cosine_schedule(
    optimizer: torch.optim.Optimizer,
    *,
    total_steps: int,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.0,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warm-up for ``warmup_steps`` optimiser steps, then a half cosine from the
    base learning rate down to ``min_lr_ratio`` times it at ``total_steps``."""
    if total_steps < 1 or warmup_steps < 0 or warmup_steps >= total_steps:
        raise ValueError("Need total_steps >= 1 and 0 <= warmup_steps < total_steps")
    if not 0 <= min_lr_ratio <= 1:
        raise ValueError("train.min_lr_ratio must be in [0, 1]")

    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def use_amp(tcfg: dict[str, Any], device: torch.device) -> bool:
    """Mixed precision (float16 autocast + gradient scaling) on CUDA when ``train.amp``."""
    return bool(tcfg.get("amp", True)) and device.type == "cuda"


@torch.no_grad()
def predict_patches(
    model: nn.Module, loader: DataLoader, device: torch.device, *, amp: bool = False
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """``(probabilities, labels, patients)`` for every patch of ``loader``, in order."""
    model.eval()
    probs, labels, patients = [], [], []
    for batch in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(batch["image"].to(device, non_blocking=True)).squeeze(1)
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        labels.append(batch["label"].numpy())
        patients += [str(p) for p in batch["patient"]]
    if not probs:
        raise ValueError("No patches to predict")
    return np.concatenate(probs).astype(float), np.concatenate(labels).astype(int), patients


def patient_scores(
    patients: Sequence[str], labels: Sequence[int], probs: Sequence[float]
) -> pd.DataFrame:
    """One row per patient: ``label`` 1 if any of their nodules is malignant, ``score``
    the highest nodule probability (over all their nodules and scans)."""
    frame = pd.DataFrame(
        {"patient": list(patients), "label": np.asarray(labels), "prob": np.asarray(probs)}
    )
    if frame.empty:
        raise ValueError("No nodules to score")
    if frame["prob"].isna().any() or frame["patient"].isna().any():
        raise ValueError("Nodule probabilities and patients must not be missing")
    grouped = frame.groupby("patient", sort=True)
    return grouped.agg(label=("label", "max"), score=("prob", "max")).reset_index()


def evaluate_level(
    run: Any,
    level: str,
    split: str,
    y_true: Sequence[int],
    y_prob: Sequence[float],
    groups: Sequence[str],
    *,
    specificity: float,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Stage 1's metrics (``clinical.evaluate.evaluate_model``: AUC + bootstrap CI, Brier,
    calibration plot, slope and intercept) plus sensitivity at ``specificity`` with a
    bootstrap CI and, with ``threshold`` (chosen on validation patients), the sensitivity
    and specificity at it. Saved under ``<split>_<level>`` in metrics.json."""
    from lungrisk.clinical.evaluate import evaluate_model

    row = evaluate_model(run, level, split, y_true, y_prob, groups)
    ev = run.config.get("evaluation", {})
    point = sensitivity_at_specificity(
        y_true,
        y_prob,
        specificity=specificity,
        seed=run.seed,
        n_bootstrap=ev.get("n_bootstrap", 2000),
        ci_level=ev.get("ci_level", 0.95),
        groups=groups,
    )
    extra: dict[str, Any] = {
        "specificity_target": specificity,
        "sens_at_spec": point.sensitivity,
        "sens_at_spec_ci_low": point.sensitivity_ci_low,
        "sens_at_spec_ci_high": point.sensitivity_ci_high,
        "spec_achieved": point.specificity,
        "threshold_at_spec": point.threshold,
    }
    if threshold is not None:
        sens, spec = sensitivity_specificity(y_true, y_prob, threshold)
        extra.update(
            val_threshold=threshold, sens_at_val_threshold=sens, spec_at_val_threshold=spec
        )
    run.save_metrics({f"{split}_{level}_operating_point": extra})
    return {"level": row.pop("model"), **row, **extra}


def append_run_row(path: str | Path, row: dict[str, Any]) -> Path:
    """Append ``row`` to the runs table (aggregates only); new columns are added."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame([row])
    if path.is_file():
        table = pd.concat([pd.read_csv(path), table], ignore_index=True)
    tmp = path.with_name(path.name + ".tmp")
    table.to_csv(tmp, index=False, float_format="%.6g")
    tmp.replace(path)
    return path


@dataclass
class NoduleTrainResult:
    run_dir: Path
    model_path: Path
    predictions_path: Path
    patch_predictions_path: Path
    runs_csv: Path
    best_epoch: int
    best_val_auc: float
    metrics: pd.DataFrame  # one row per level and split (aggregates)
    history: list[dict[str, Any]]


def _check_nodule_config(cfg: dict[str, Any]) -> float:
    tcfg = cfg["train"]
    if tcfg.get("loss", "weighted_bce") not in LOSSES:
        raise ValueError(f"train.loss must be one of {LOSSES}")
    specificity = float(cfg.get("evaluation", {}).get("specificity", 0.9))
    if not 0 < specificity < 1:
        raise ValueError("evaluation.specificity must be in (0, 1)")
    for key in ("epochs", "batch_size", "early_stopping_patience"):
        if int(tcfg[key]) < 1:
            raise ValueError(f"train.{key} must be >= 1")
    return specificity


def train_nodule_model(cfg: dict[str, Any]) -> NoduleTrainResult:
    """Train and evaluate a nodule malignancy model on the patches of ``make patches``.

    Train / val / test patients come from ``splits.json`` (checked against the shared
    split). AdamW, warm-up + cosine learning rate per step, mixed precision on CUDA, and
    early stopping on the validation AUC (nodule level): the best epoch is reloaded.
    Evaluation on val and test, per nodule (bootstrap over patients) and per patient
    (score = highest nodule probability); the sensitivity threshold is taken from val.
    """
    from lungrisk.ct.dataset import nodule_datasets

    tcfg = cfg["train"]
    specificity = _check_nodule_config(cfg)
    dims = patch_dims(cfg["model"])
    dataset_name = tcfg.get("dataset", "luna25")
    # Before start_run, so missing patches or splits do not leave an empty run folder.
    data = nodule_datasets(cfg, dataset_name, dims=dims)
    for name, ds in data.items():
        if len(ds) == 0 or len(set(ds.labels)) < 2:
            raise ValueError(
                f"The {name} patches need both classes (found {sorted(set(ds.labels))})"
            )
    train_ds, val_ds, test_ds = data["train"], data["val"], data["test"]
    seed = int(cfg["seed"])

    with start_run(cfg) as run:  # seeds Python / NumPy / torch
        device = resolve_device(tcfg.get("device", "auto"))
        amp = use_amp(tcfg, device)
        set_global_seed(seed)
        model = build_patch_model(cfg["model"])
        crop = int(cfg["augment"]["crop"])
        check_patch_input(model, (1, crop, crop, crop) if dims == 3 else (3, crop, crop))
        model.to(device)
        loss_fn = make_loss(tcfg, train_ds.labels).to(device)

        batch_size = int(tcfg["batch_size"])
        loader_kw: dict[str, Any] = {
            "batch_size": batch_size,
            "num_workers": int(tcfg.get("num_workers", 0)),
            "pin_memory": device.type == "cuda",
        }
        train_loader = DataLoader(
            train_ds,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
            drop_last=len(train_ds) > batch_size,  # avoid 1-sample BatchNorm batches
            **loader_kw,
        )
        eval_loaders = {
            "val": DataLoader(val_ds, shuffle=False, **loader_kw),
            "test": DataLoader(test_ds, shuffle=False, **loader_kw),
        }
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(tcfg["lr"]),
            weight_decay=float(tcfg.get("weight_decay", 0)),
        )
        epochs, steps_per_epoch = int(tcfg["epochs"]), len(train_loader)
        scheduler = cosine_schedule(
            optimizer,
            total_steps=epochs * steps_per_epoch,
            warmup_steps=min(int(tcfg.get("warmup_epochs", 0)), epochs - 1) * steps_per_epoch,
            min_lr_ratio=float(tcfg.get("min_lr_ratio", 0.0)),
        )
        scaler = torch.amp.GradScaler("cuda", enabled=amp)  # amp is CUDA only
        stopper = EarlyStopping(int(tcfg["early_stopping_patience"]), mode="max")
        model_path = Path(cfg["paths"].get("models_dir", "models")) / run.dir.name / "model.pt"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info(
            "%s on %s: %d / %d / %d train / val / test patches, device %s, mixed precision %s",
            cfg["model"]["architecture"],
            dataset_name,
            len(train_ds),
            len(val_ds),
            len(test_ds),
            device,
            "on" if amp else "off",
        )

        history: list[dict[str, Any]] = []
        for epoch in range(epochs):
            train_ds.set_epoch(epoch)
            model.train()
            total, seen = 0.0, 0
            for batch in train_loader:
                x = batch["image"].to(device, non_blocking=True)
                y = batch["label"].to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                    logits = model(x).squeeze(1)
                loss = loss_fn(logits.float(), y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                total += loss.item() * len(y)
                seen += len(y)
            val_prob, val_y, _ = predict_patches(model, eval_loaders["val"], device, amp=amp)
            val_auc = float(roc_auc_score(val_y, val_prob))
            improved = stopper.step(val_auc)
            if improved:
                torch.save(model.state_dict(), model_path)
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": total / max(seen, 1),
                    "val_auc": val_auc,
                    "lr": optimizer.param_groups[0]["lr"],
                }
            )
            logger.info(
                "epoch %d: train_loss %.4f val_auc %.4f%s",
                epoch,
                history[-1]["train_loss"],
                val_auc,
                " (best)" if improved else "",
            )
            if stopper.should_stop:
                logger.info("Early stopping after epoch %d", epoch)
                break

        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        preds = {
            name: predict_patches(model, loader, device, amp=amp)
            for name, loader in eval_loaders.items()
        }

        rows, patient_level = [], {}
        for level in LEVELS:
            threshold = None
            for split in ("val", "test"):
                prob, y, patients = preds[split]
                if level == "nodule":
                    yy, pp, groups = y, prob, patients
                else:
                    scores = patient_scores(patients, y, prob)
                    patient_level[split] = scores
                    yy, pp, groups = scores["label"], scores["score"], scores["patient"]
                row = evaluate_level(
                    run, level, split, yy, pp, groups, specificity=specificity, threshold=threshold
                )
                rows.append(row)
                if split == "val":
                    threshold = row["threshold_at_spec"]
        table = pd.DataFrame(rows)
        table.to_csv(run.dir / METRICS_FILE, index=False, float_format="%.6g")

        # Per-patch and per-patient predictions: gitignored predictions_dir, never reports/.
        data_cfg = cfg["data"]
        cols = {"patient_col": data_cfg["patient_col"], "label_col": data_cfg["label_col"]}
        pred_dir = predictions_dir(cfg)
        patch_rows = [
            pd.DataFrame(
                {
                    "patch_id": [f.stem for f in ds.files],
                    cols["patient_col"]: preds[name][2],
                    "split": name,
                    cols["label_col"]: preds[name][1],
                    "prob": preds[name][0],
                }
            )
            for name, ds in (("val", val_ds), ("test", test_ds))
        ]
        pred_dir.mkdir(parents=True, exist_ok=True)
        patch_predictions_path = pred_dir / f"{run.dir.name}_{NODULE_STAGE}_patches.csv"
        pd.concat(patch_rows, ignore_index=True).to_csv(patch_predictions_path, index=False)
        predictions_path = save_predictions(
            pd.concat(
                [
                    make_predictions(
                        patient_level[split]["patient"],
                        kind,
                        patient_level[split]["label"],
                        patient_level[split]["score"],
                        **cols,
                    )
                    for split, kind in (("val", OOF), ("test", TEST))
                ],
                ignore_index=True,
            ),
            prediction_path(pred_dir, run.dir.name, NODULE_STAGE),
            **cols,
        )

        n = {
            f"n_{name}_{unit}": len(ds) if unit == "patches" else len(set(ds.patients))
            for name, ds in data.items()
            for unit in ("patches", "patients")
        }
        best_val_auc = float(stopper.best)
        run.save_metrics({"epochs": history}, filename="history.json")
        artifacts = {
            "task": NODULE_TASK,
            "dataset": dataset_name,
            "model": cfg["model"],
            "dims": dims,
            "model_path": str(model_path),
            "predictions_path": str(predictions_path),
            "patch_predictions_path": str(patch_predictions_path),
            "loss": tcfg.get("loss", "weighted_bce"),
            "best_epoch": stopper.best_step,
            "best_val_auc": best_val_auc,
            "epochs_run": len(history),
            "device": str(device),
            "amp": amp,
            **n,
        }
        run.save_metrics(artifacts, filename="artifacts.json")

        summary: dict[str, Any] = {
            "run": run.dir.name,
            "architecture": cfg["model"]["architecture"],
            "dims": dims,
            "pretrained": bool(cfg["model"].get("pretrained", True)) if dims == 2 else False,
            "loss": artifacts["loss"],
            "epochs_run": len(history),
            "best_epoch": stopper.best_step,
            "best_val_auc": best_val_auc,
            "device": str(device),
            "amp": amp,
            "seed": seed,
            "specificity_target": specificity,
            **n,
        }
        for row in rows:
            prefix = f"{row['split']}_{row['level']}_"
            keys = _RUN_METRICS if row["split"] == "test" else ("auc", "brier")
            summary.update({prefix + k: row[k] for k in keys})
            if row["split"] == "test":
                summary[prefix + "sens_at_val_threshold"] = row["sens_at_val_threshold"]
                summary[prefix + "spec_at_val_threshold"] = row["spec_at_val_threshold"]
        summary.update(run_dir=str(run.dir), model_path=str(model_path))
        runs_csv = append_run_row(
            cfg.get("evaluation", {}).get("runs_csv", "reports/stage2_runs.csv"), summary
        )

    return NoduleTrainResult(
        run_dir=run.dir,
        model_path=model_path,
        predictions_path=predictions_path,
        patch_predictions_path=patch_predictions_path,
        runs_csv=runs_csv,
        best_epoch=stopper.best_step,
        best_val_auc=best_val_auc,
        metrics=table,
        history=history,
    )


def format_nodule_metrics(table: pd.DataFrame) -> str:
    lines = []
    for row in table.to_dict(orient="records"):
        line = (
            f"{row['split']:5s} {row['level']:8s} AUC {row['auc']:.3f} "
            f"({row['ci_level']:.0%} CI {row['auc_ci_low']:.3f}-{row['auc_ci_high']:.3f})  "
            f"Brier {row['brier']:.4f}  sens at {row['specificity_target']:.0%} spec "
            f"{row['sens_at_spec']:.3f} ({row['sens_at_spec_ci_low']:.3f}-"
            f"{row['sens_at_spec_ci_high']:.3f})  n={row['n']}"
        )
        if row["split"] == "test":
            line += (
                f"\n{'':15s}at the val threshold: sensitivity {row['sens_at_val_threshold']:.3f}, "
                f"specificity {row['spec_at_val_threshold']:.3f}"
            )
        lines.append(line)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the Stage 2 CT model.")
    parser.add_argument("--config", default="configs/ct.yaml", help="YAML config path")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if cfg.get("task") == NODULE_TASK:
        nodule = train_nodule_model(cfg)
        print(format_nodule_metrics(nodule.metrics))
        print(f"Best epoch: {nodule.best_epoch} (val AUC {nodule.best_val_auc:.3f})")
        print(f"Run folder: {nodule.run_dir}\nWeights: {nodule.model_path}")
        print(f"Runs table: {nodule.runs_csv}")
        return
    result = train_ct(cfg)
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
