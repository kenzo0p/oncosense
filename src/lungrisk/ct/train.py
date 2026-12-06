"""Train and evaluate the Stage 2 CT model on cached volumes.

    make preprocess-ct   # once per preprocess setting (lung mask, crop, window, resize)
    make train-ct        # = python -m lungrisk.ct.train --config configs/ct.yaml

Protocol (all splits by patient, see CLAUDE.md):

1. Take train / test from the shared patient split (``split.file``, made by
   ``make split``): the same test patients as every other stage.
2. Split the training patients into train / validation (``train.val_size``). The
   validation patients are always a subset of the shared training patients.
3. Train with BCE loss; after every epoch compute validation loss. Keep the epoch with
   the lowest validation loss (a proper scoring rule, so calibration is not traded away
   for AUC) and stop early after ``train.early_stopping_patience`` epochs without a gain.
4. Reload the best epoch; evaluate on validation (``val``, optimistic: it chose the
   epoch) and once on the held-out test patients (``test``).

Writes AUC with 95% bootstrap CI, Brier and calibration plots, plus ``history.json``
(per-epoch losses) and ``artifacts.json`` to ``reports/runs/<run>/``. The best weights go
to ``models/<run>/model.pt`` and per-patient predictions to
``data/processed/predictions/<run>_ct.csv`` (both gitignored; never in reports/).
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
from lungrisk.common.splits import patient_train_test_split
from lungrisk.common.tracking import start_run
from lungrisk.ct.cohort import VOLUME_COL
from lungrisk.ct.data import CTVolumeDataset, load_processed_manifest, make_augment
from lungrisk.ct.model import build_ct_model, check_input_shape

logger = get_logger(__name__)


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
    history: list[dict[str, Any]]
    # Kept in memory only (for checks); never saved to reports/.
    train_patients: set[Any] = field(repr=False)
    val_patients: set[Any] = field(repr=False)
    test_patients: set[Any] = field(repr=False)


def _dataset(frame: pd.DataFrame, label_col: str, **kwargs: Any) -> CTVolumeDataset:
    return CTVolumeDataset(frame[VOLUME_COL].tolist(), frame[label_col].tolist(), **kwargs)


def _loader(dataset: CTVolumeDataset, tcfg: dict[str, Any], **kwargs: Any) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=int(tcfg["batch_size"]),
        num_workers=int(tcfg.get("num_workers", 0)),
        **kwargs,
    )


def train_ct(cfg: dict[str, Any]) -> CTTrainResult:
    data, tcfg = cfg["data"], cfg["train"]
    patient_col, label_col = data["patient_col"], data["label_col"]
    seed = cfg["seed"]
    manifest = load_processed_manifest(cfg)
    stratify = label_col if cfg["split"].get("stratify", True) else None
    # Before start_run, so a missing / incomplete split does not leave an empty run folder.
    train_all, test = apply_split(
        manifest, load_split(cfg["split"]["file"], patient_col=patient_col), patient_col=patient_col
    )

    with start_run(cfg) as run:  # seeds Python / NumPy / torch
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

        device = resolve_device(tcfg.get("device", "auto"))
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
        val_loader = _loader(_dataset(val, label_col), tcfg, shuffle=False)
        test_loader = _loader(_dataset(test, label_col), tcfg, shuffle=False)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(tcfg["lr"]),
            weight_decay=float(tcfg.get("weight_decay", 0.0)),
        )
        loss_fn = nn.BCEWithLogitsLoss()
        stopper = EarlyStopping(int(tcfg["early_stopping_patience"]))
        model_path = Path(cfg["paths"].get("models_dir", "models")) / run.dir.name / "model.pt"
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
                "epoch %d: train_loss %.4f val_loss %.4f val_auc %s%s",
                epoch,
                history[-1]["train_loss"],
                val_loss,
                "n/a" if val_auc is None else f"{val_auc:.3f}",
                " (best)" if improved else "",
            )
            if stopper.should_stop:
                logger.info("Early stopping after epoch %d", epoch)
                break

        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        val_prob, val_y, _ = predict(model, val_loader, device)
        test_prob, test_y, _ = predict(model, test_loader, device)
        val_metrics = run.evaluate_binary("val", val_y, val_prob, groups=val[patient_col])
        test_metrics = run.evaluate_binary("test", test_y, test_prob, groups=test[patient_col])

        predictions_dir = Path(cfg["paths"].get("predictions_dir", "data/processed/predictions"))
        predictions_dir.mkdir(parents=True, exist_ok=True)
        predictions_path = predictions_dir / f"{run.dir.name}_ct.csv"
        splits = (("val", val, val_y, val_prob), ("test", test, test_y, test_prob))
        parts = [
            pd.DataFrame(
                {patient_col: fr[patient_col].to_numpy(), "split": name, label_col: y, "ct_prob": p}
            )
            for name, fr, y, p in splits
        ]
        pd.concat(parts).to_csv(predictions_path, index=False)

        run.save_metrics({"epochs": history}, filename="history.json")
        run.save_metrics(
            {
                "model_path": str(model_path),
                "predictions_path": str(predictions_path),
                "architecture": cfg["model"]["architecture"],
                "best_epoch": stopper.best_step,
                "epochs_run": len(history),
                "device": str(device),
                "n_train_patients": len(train),
                "n_val_patients": len(val),
                "n_test_patients": len(test),
            },
            filename="artifacts.json",
        )

    return CTTrainResult(
        run_dir=run.dir,
        model_path=model_path,
        predictions_path=predictions_path,
        best_epoch=stopper.best_step,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        history=history,
        train_patients=set(train[patient_col]),
        val_patients=set(val[patient_col]),
        test_patients=set(test[patient_col]),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the Stage 2 CT model.")
    parser.add_argument("--config", default="configs/ct.yaml", help="YAML config path")
    args = parser.parse_args(argv)

    result = train_ct(load_config(args.config))
    for name, m in (("Validation", result.val_metrics), ("Test", result.test_metrics)):
        print(
            f"{name:10s} AUC {m.auc:.3f} ({m.ci_level:.0%} CI {m.auc_ci_low:.3f}-"
            f"{m.auc_ci_high:.3f})  Brier {m.brier:.4f}  n={m.n}"
        )
    print(f"Best epoch: {result.best_epoch}\nRun folder: {result.run_dir}")


if __name__ == "__main__":
    main()
