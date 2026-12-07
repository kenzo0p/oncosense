"""Per-patient prediction files: how one stage hands its outputs to the next.

Stage 1 (clinical), Stage 2 (CT) and Stage 3 (fusion) each write one CSV per run to
``paths.predictions_dir`` (``data/processed/predictions/``, gitignored: it holds patient
IDs), named ``<run folder>_<stage>.csv``, one row per patient, with columns

    <patient_col>, split, <label_col>, prob

``split`` says how ``prob`` was made:

* ``oof``: a *training* patient of the shared split, predicted by a model that was not
  fitted on that patient: cross-validation out-of-fold predictions or, for Stage 2
  without ``train.cv_folds``, the validation patients (used only to choose the epoch).
* ``test``: a test patient of the shared split, predicted by the final model.

Stage 3 fits its meta-model on ``oof`` rows only and evaluates on ``test`` rows, so it
never uses a prediction for a patient the input model was trained on.
:func:`check_against_split` enforces this against the shared split file.

Tests in ``tests/test_predictions.py``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from lungrisk.common import cohort_split
from lungrisk.common.config import ConfigError
from lungrisk.common.splits import PatientLeakageError
from lungrisk.common.tables import patient_ids_as_text, read_table
from lungrisk.common.validation import check_patient_table

SPLIT_COL = "split"
PROB_COL = "prob"
OOF, TEST = "oof", "test"
# Which shared-split group each prediction split must belong to.
_SHARED_SPLIT = {OOF: cohort_split.TRAIN, TEST: cohort_split.TEST}
_RUN_STAMP = re.compile(r"^\d{8}-\d{6}_")  # run folders start with YYYYmmdd-HHMMSS_


def predictions_dir(cfg: dict[str, Any]) -> Path:
    """``paths.predictions_dir``; required so per-patient files never land somewhere unplanned."""
    path = (cfg.get("paths") or {}).get("predictions_dir")
    if not path:
        raise ConfigError(
            "Set paths.predictions_dir (see configs/base.yaml); per-patient predictions "
            "go there, never to reports/"
        )
    return Path(path)


def prediction_path(directory: str | Path, run_name: str, stage: str) -> Path:
    """``<directory>/<run folder>_<stage>.csv`` (the name :func:`latest_predictions` finds)."""
    return Path(directory) / f"{run_name}_{stage}.csv"


def run_name_from_prediction_path(path: str | Path, stage: str) -> str:
    """Inverse of :func:`prediction_path`: ``.../<run>_<stage>.csv`` -> ``<run>``."""
    name, suffix = Path(path).name, f"_{stage}.csv"
    if not name.endswith(suffix) or len(name) == len(suffix):
        raise ValueError(f"{name!r} is not a {stage} prediction file (<run>{suffix})")
    return name[: -len(suffix)]


def make_predictions(
    patients: ArrayLike,
    split: str | Sequence[str],
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    patient_col: str,
    label_col: str,
) -> pd.DataFrame:
    """Build a prediction table (not yet validated; :func:`save_predictions` checks it)."""
    ids = pd.Series(np.asarray(patients, dtype=object))
    return pd.DataFrame(
        {
            patient_col: patient_ids_as_text(ids).to_numpy(),
            SPLIT_COL: split,
            label_col: np.asarray(y_true),
            PROB_COL: np.asarray(y_prob, dtype=float),
        }
    )


def check_predictions(
    frame: pd.DataFrame, *, patient_col: str, label_col: str, name: str = "predictions"
) -> None:
    """Raise unless ``frame`` is a valid prediction table (see the module docstring)."""
    missing = [c for c in (patient_col, SPLIT_COL, label_col, PROB_COL) if c not in frame.columns]
    if missing:
        raise KeyError(f"Columns missing from {name}: {missing}")
    check_patient_table(frame, patient_col=patient_col, label_col=label_col, table=name)
    bad = set(frame[SPLIT_COL].dropna()) - {OOF, TEST}
    if bad or frame[SPLIT_COL].isna().any():
        raise ValueError(f"'{SPLIT_COL}' in {name} must be '{OOF}' or '{TEST}', got {sorted(bad)}")
    prob = pd.to_numeric(frame[PROB_COL], errors="coerce")
    if prob.isna().any() or not prob.between(0, 1).all():
        raise ValueError(f"'{PROB_COL}' in {name} must be probabilities in [0, 1] (no NaN)")


def save_predictions(
    frame: pd.DataFrame, path: str | Path, *, patient_col: str, label_col: str
) -> Path:
    """Validate and write ``frame`` as CSV. The input frame is not modified."""
    check_predictions(frame, patient_col=patient_col, label_col=label_col)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame[[patient_col, SPLIT_COL, label_col, PROB_COL]].to_csv(path, index=False)
    return path


def load_predictions(path: str | Path, *, patient_col: str, label_col: str) -> pd.DataFrame:
    """Read and validate a prediction file; patient IDs are text, labels int."""
    frame = read_table(path, patient_col=patient_col)
    check_predictions(frame, patient_col=patient_col, label_col=label_col, name=str(path))
    out = frame[[patient_col, SPLIT_COL, label_col, PROB_COL]].copy()
    return out.astype({SPLIT_COL: object, label_col: int, PROB_COL: float})


def check_against_split(
    preds: pd.DataFrame,
    split_table: pd.DataFrame,
    *,
    patient_col: str,
    name: str = "predictions",
) -> None:
    """Raise unless every ``oof`` row is a training patient and every ``test`` row a test
    patient of the shared split (``split_table``, from ``cohort_split.load_split``).

    A mismatch means the file was made with a different split file; using it would let a
    test patient's own training data into the fusion model, so it is refused.
    """
    lookup = dict(
        zip(
            patient_ids_as_text(split_table[patient_col]),
            split_table[cohort_split.SPLIT_COL],
            strict=True,
        )
    )
    assigned = patient_ids_as_text(preds[patient_col]).map(lookup)
    n_missing = int(assigned.isna().sum())
    if n_missing:
        raise ValueError(
            f"{name}: {n_missing} patient(s) are not in the shared split file; the file was "
            "made with a different split. Re-run that stage after `make split`."
        )
    expected = preds[SPLIT_COL].map(_SHARED_SPLIT)
    wrong = assigned.to_numpy() != expected.to_numpy()
    if wrong.any():
        oof_but_test = int(((preds[SPLIT_COL] == OOF) & (assigned == cohort_split.TEST)).sum())
        raise PatientLeakageError(
            f"{name}: {int(wrong.sum())} patient(s) disagree with the shared split "
            f"({oof_but_test} test patient(s) marked '{OOF}'); the file was made with a "
            "different split. Re-run that stage."
        )


def latest_predictions(directory: str | Path, stage: str, run_name: str | None = None) -> Path:
    """Newest ``<run folder>_<stage>.csv`` in ``directory`` (by run timestamp, then mtime).

    With ``run_name``, only runs of that name (run folder ``<timestamp>_<run_name>``).
    """
    suffix = f"_{stage}.csv"
    candidates = [
        p
        for p in Path(directory).glob(f"*{suffix}")
        if _RUN_STAMP.match(p.name)
        and len(p.name) > 16 + len(suffix)
        and (run_name is None or p.name[16 : -len(suffix)] == run_name)
    ]
    if not candidates:
        which = f"{stage} predictions" + (f" of run {run_name!r}" if run_name else "")
        raise FileNotFoundError(
            f"No {which} (<run>{suffix}) in {directory}; train that stage first "
            "or give the file's path in the config"
        )
    return max(candidates, key=lambda p: (p.name[:15], p.stat().st_mtime_ns, p.name))
