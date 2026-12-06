"""One patient-level train/test split, saved to a file and shared by every stage.

    make split   # = python -m lungrisk.common.cohort_split --config configs/clinical.yaml
                 #     --config configs/ct.yaml --config configs/nodules.yaml

Why: if each stage split its own cohort, a patient with clinical data and a CT scan could
be a test patient in Stage 1 and a training patient in Stage 2. Stage 3 (fusion) would
then be tested on patients one of its inputs was trained on. Every stage therefore reads
the same split file (``split.file``, default ``data/processed/splits.csv``: gitignored,
since it holds patient IDs) with columns ``<patient_col>, split`` (``train`` / ``test``).

* First run: stratified split (``split.test_size``, ``seed``) of the union of every
  cohort table the configs point at (``data.clinical_path``, ``data.ct_manifest``,
  ``data.nodule_patients``: the patients of the nodule patches, ``lungrisk.ct.dataset``).
  Configs naming different split files (e.g. the synthetic Stage 1 cohort's own file)
  are split separately. A table whose ID / label columns have other names is read
  through ``data.columns`` (``{patient_col: <column>, label_col: <column>}``).
* Later runs never move an existing patient, so a test set stays fixed once used. New
  patients go to test when a seeded hash of their ID is below ``test_size``: stable and
  order-independent, but not stratified.
* Delete the file to re-split only while no model has been evaluated on the test set.

Tests in ``tests/test_cohort_split.py``.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

from lungrisk.common.config import load_config
from lungrisk.common.log import get_logger
from lungrisk.common.splits import assert_no_patient_overlap, patient_train_test_split
from lungrisk.common.tables import patient_ids_as_text, read_table
from lungrisk.common.validation import check_patient_table

logger = get_logger(__name__)

SPLIT_COL = "split"
TRAIN, TEST = "train", "test"
# data.* keys that point at cohort tables
SOURCE_KEYS = ("clinical_path", "ct_manifest", "nodule_patients")
DEFAULT_CONFIGS = ("configs/clinical.yaml", "configs/ct.yaml", "configs/nodules.yaml")


def _hash_unit(seed: int, patient: str) -> float:
    """Deterministic value in [0, 1) from (seed, patient ID)."""
    digest = hashlib.sha256(f"{seed}:{patient}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def check_split_table(table: pd.DataFrame, *, patient_col: str) -> None:
    missing = [c for c in (patient_col, SPLIT_COL) if c not in table.columns]
    if missing:
        raise ValueError(f"Split file is missing column(s) {missing}")
    if table[patient_col].isna().any() or table[patient_col].duplicated().any():
        raise ValueError("Split file must list each patient exactly once")
    bad = set(table[SPLIT_COL]) - {TRAIN, TEST}
    if bad:
        raise ValueError(f"Split file has values other than train/test: {sorted(bad)}")


def assign_split(
    cohort: pd.DataFrame,
    *,
    patient_col: str,
    label_col: str,
    test_size: float,
    seed: int,
    stratify: bool = True,
    existing: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return ``[patient_col, split]`` covering every patient in ``cohort``.

    Patients already in ``existing`` keep their assignment.
    """
    if not 0 < test_size < 1:
        raise ValueError("split.test_size must be between 0 and 1")
    cohort = cohort.assign(**{patient_col: patient_ids_as_text(cohort[patient_col])})
    check_patient_table(cohort, patient_col=patient_col, label_col=label_col, table="cohort")

    if existing is None or existing.empty:
        train, test = patient_train_test_split(
            cohort,
            patient_col=patient_col,
            test_size=test_size,
            seed=seed,
            label_col=label_col if stratify else None,
        )
        table = pd.concat(
            [train[[patient_col]].assign(split=TRAIN), test[[patient_col]].assign(split=TEST)]
        )
    else:
        existing = existing.assign(**{patient_col: patient_ids_as_text(existing[patient_col])})
        check_split_table(existing, patient_col=patient_col)
        new_ids = cohort.loc[~cohort[patient_col].isin(existing[patient_col]), patient_col]
        added = pd.DataFrame(
            {
                patient_col: new_ids.to_numpy(),
                SPLIT_COL: [TEST if _hash_unit(seed, p) < test_size else TRAIN for p in new_ids],
            }
        )
        table = pd.concat([existing[[patient_col, SPLIT_COL]], added])
    table = table.astype({patient_col: object, SPLIT_COL: object})  # same dtypes either way
    return table.sort_values(patient_col).reset_index(drop=True)


def load_split(path: str | Path, *, patient_col: str) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No patient split at {path}; run `make split` first")
    table = read_table(path, patient_col=patient_col)
    check_split_table(table, patient_col=patient_col)
    return table.astype({SPLIT_COL: object})


def apply_split(
    frame: pd.DataFrame, split_table: pd.DataFrame, *, patient_col: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Partition ``frame`` rows into (train, test) by the shared split."""
    ids = patient_ids_as_text(frame[patient_col])
    lookup = dict(
        zip(patient_ids_as_text(split_table[patient_col]), split_table[SPLIT_COL], strict=True)
    )
    assigned = ids.map(lookup)
    n_missing = int(ids[assigned.isna()].nunique())
    if n_missing:
        raise ValueError(
            f"{n_missing} patient(s) are not in the split file; run `make split` to assign "
            "them (existing assignments are kept)"
        )
    train, test = frame[assigned == TRAIN], frame[assigned == TEST]
    if train.empty or test.empty:
        raise ValueError("The shared split leaves this cohort with no train or no test patients")
    assert_no_patient_overlap(train, test, patient_col=patient_col)
    return train, test


def _shared_setting(configs: list[dict[str, Any]], getter: Any, name: str) -> Any:
    values = {repr(getter(cfg)) for cfg in configs}
    if len(values) != 1:
        raise ValueError(f"Configs disagree on {name}: {sorted(values)}")
    return getter(configs[0])


def collect_cohort(configs: list[dict[str, Any]]) -> pd.DataFrame:
    """Union of ``[patient, label]`` from every cohort table the configs point at."""
    patient_col = _shared_setting(configs, lambda c: c["data"]["patient_col"], "patient_col")
    label_col = _shared_setting(configs, lambda c: c["data"]["label_col"], "label_col")
    parts = []
    for cfg in configs:
        for key in SOURCE_KEYS:
            path = cfg["data"].get(key)
            if path is None:
                continue
            if not Path(path).is_file():
                logger.warning("Skipping %s: %s does not exist", key, path)
                continue
            columns = cfg["data"].get("columns") or {}
            id_col = columns.get(patient_col) or patient_col
            y_col = columns.get(label_col) or label_col
            table = read_table(path, patient_col=id_col).rename(
                columns={id_col: patient_col, y_col: label_col}
            )
            check_patient_table(table, patient_col=patient_col, label_col=label_col, table=path)
            part = table[[patient_col, label_col]].copy()
            part[label_col] = part[label_col].astype(int)
            parts.append(part)
            logger.info("Cohort source %s: %d patients", key, len(table))
    if not parts:
        raise FileNotFoundError(f"No cohort tables found (data.{' / data.'.join(SOURCE_KEYS)})")

    cohort = pd.concat(parts).drop_duplicates()
    n_labels = cohort.groupby(patient_col)[label_col].nunique()
    if (n_labels > 1).any():
        raise ValueError(
            f"{int((n_labels > 1).sum())} patient(s) have different labels in different "
            "cohort tables; fix the source data first"
        )
    return cohort.reset_index(drop=True)


def make_split(configs: list[dict[str, Any]]) -> pd.DataFrame:
    """Create or extend the shared split file from the cohorts in ``configs``."""
    split_file = Path(_shared_setting(configs, lambda c: c["split"]["file"], "split.file"))
    test_size = _shared_setting(configs, lambda c: c["split"]["test_size"], "split.test_size")
    stratify = _shared_setting(configs, lambda c: c["split"].get("stratify", True), "stratify")
    seed = _shared_setting(configs, lambda c: c["seed"], "seed")
    patient_col = configs[0]["data"]["patient_col"]

    cohort = collect_cohort(configs)
    existing = load_split(split_file, patient_col=patient_col) if split_file.is_file() else None
    table = assign_split(
        cohort,
        patient_col=patient_col,
        label_col=configs[0]["data"]["label_col"],
        test_size=test_size,
        seed=seed,
        stratify=stratify,
        existing=existing,
    )
    split_file.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(split_file, index=False)
    n_new = len(table) - (0 if existing is None else len(existing))
    logger.info(
        "Split %s: %d train, %d test patients (%d newly assigned)",
        split_file,
        int((table[SPLIT_COL] == TRAIN).sum()),
        int((table[SPLIT_COL] == TEST).sum()),
        n_new,
    )
    return table


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Create or extend the shared patient split.")
    parser.add_argument(
        "--config",
        action="append",
        help="Stage config(s) whose cohort tables to include (repeatable). "
        f"Default: {' '.join(DEFAULT_CONFIGS)}",
    )
    args = parser.parse_args(argv)
    groups: dict[str, list[dict[str, Any]]] = {}
    for path in args.config or DEFAULT_CONFIGS:
        cfg = load_config(path)
        groups.setdefault(str(cfg["split"]["file"]), []).append(cfg)
    done = 0
    for split_file, configs in groups.items():
        try:
            table = make_split(configs)
        except FileNotFoundError as exc:
            if len(groups) == 1:
                raise
            logger.warning("Skipping split file %s: %s", split_file, exc)
            continue
        done += 1
        counts = table[SPLIT_COL].value_counts()
        print(f"{split_file}: {counts.get(TRAIN, 0)} train / {counts.get(TEST, 0)} test patients")
    if not done:
        raise FileNotFoundError("No cohort tables found for any split file")


if __name__ == "__main__":
    main()
