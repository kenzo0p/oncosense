"""LUNA25 clinical fields per patient (age, sex): the input of a Stage 1 run whose
clinical risk the fusion model stacks with the CT nodule score.

    make luna25-clinical   # python -m lungrisk.fusion.luna25 --config configs/clinical_luna25.yaml
    make train-clinical CLINICAL_CONFIG=configs/clinical_luna25.yaml

* Patients and labels: the LUNA25 patients of the nodule patient table written by
  ``make patches`` (``luna25_clinical.patients``; label 1 = any malignant nodule), so the
  clinical and CT inputs of the fusion have the same patients and the same labels.
* ``age``: ``Age_at_StudyDate`` of the patient's first study (earliest ``StudyDate``);
  missing if not recorded there (Stage 1 imputes it and flags it as missing).
* ``sex``: ``Gender`` as written in the file. No data dictionary documents its codes, so
  Stage 1 maps them with ``data.values.sex`` in the config, which the project owner fills
  in from the file; the codes found are printed here, and training stops on any code
  that is not mapped.

Full NLST clinical data will replace this table later (``configs/clinical_nlst.yaml``).
Tests in ``tests/test_fusion_luna25.py``; synthetic data only.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from lungrisk.common.config import load_config
from lungrisk.common.datasets import LUNA25_PATIENT_COL, load_luna25_table
from lungrisk.common.log import get_logger
from lungrisk.common.tables import patient_ids_as_text

logger = get_logger(__name__)

AGE_COL, SEX_COL = "Age_at_StudyDate", "Gender"
DATASET = "luna25"


def luna25_clinical_table(
    luna25: pd.DataFrame, patients: pd.DataFrame, *, patient_col: str, label_col: str
) -> pd.DataFrame:
    """One row per LUNA25 patient of ``patients``: ``patient_col, label_col, age, sex``.

    ``luna25``: the LUNA25 CSV (``load_luna25_table``); ``patients``: the nodule patient
    table (``patient_col``, ``label_col``, ``dataset``). Inputs are not modified.
    """
    for name, frame, cols in (
        ("LUNA25 table", luna25, (LUNA25_PATIENT_COL, "StudyDate", AGE_COL, SEX_COL)),
        ("patient table", patients, (patient_col, label_col, "dataset")),
    ):
        missing = [c for c in cols if c not in frame.columns]
        if missing:
            raise KeyError(f"{name}: columns missing {missing}")
    keep = patients["dataset"].astype(str).str.split("+").map(lambda d: DATASET in d)
    wanted = patients.loc[keep, [patient_col, label_col]].copy()
    wanted[patient_col] = patient_ids_as_text(wanted[patient_col])
    if wanted.empty:
        raise ValueError("The patient table has no LUNA25 patients; run `make patches` first")
    if wanted[patient_col].isna().any() or wanted[patient_col].duplicated().any():
        raise ValueError("The patient table must list each patient once, with an ID")

    rows = luna25[[LUNA25_PATIENT_COL, "StudyDate", AGE_COL, SEX_COL]].copy()
    rows[LUNA25_PATIENT_COL] = patient_ids_as_text(rows[LUNA25_PATIENT_COL])
    rows = rows[rows[LUNA25_PATIENT_COL].isin(set(wanted[patient_col]))]
    absent = set(wanted[patient_col]) - set(rows[LUNA25_PATIENT_COL])
    if absent:
        raise ValueError(
            f"{len(absent)} LUNA25 patient(s) of the patient table are not in the LUNA25 CSV"
        )
    rows["_date"] = pd.to_datetime(rows["StudyDate"], format="%Y%m%d", errors="coerce")
    rows["_age"] = pd.to_numeric(rows[AGE_COL], errors="coerce")

    sexes = rows.dropna(subset=[SEX_COL]).groupby(LUNA25_PATIENT_COL)[SEX_COL].nunique()
    if (sexes > 1).any():
        raise ValueError(
            f"{int((sexes > 1).sum())} LUNA25 patient(s) have more than one {SEX_COL} value"
        )
    first_date = rows.groupby(LUNA25_PATIENT_COL)["_date"].transform("min")
    first = rows[(rows["_date"] == first_date) | first_date.isna()]
    age = first.groupby(LUNA25_PATIENT_COL)["_age"].first()  # first non-missing value
    sex = rows.groupby(LUNA25_PATIENT_COL)[SEX_COL].first()

    out = wanted.assign(
        age=wanted[patient_col].map(age).astype(float),
        sex=wanted[patient_col].map(sex),
    )
    out[label_col] = out[label_col].astype(int)
    return out.sort_values(patient_col).reset_index(drop=True)


def build(cfg: Mapping[str, Any]) -> tuple[pd.DataFrame, Path]:
    data = cfg["data"]
    patient_col, label_col = data["patient_col"], data["label_col"]
    patients_path = Path((cfg.get("luna25_clinical") or {}).get("patients") or "")
    if not patients_path.is_file():
        raise FileNotFoundError(
            f"No nodule patient table at {patients_path} (luna25_clinical.patients); run "
            "`make patches` first"
        )
    patients = pd.read_csv(patients_path, dtype={patient_col: str})
    luna25 = load_luna25_table(cfg["datasets"]["luna25"]["csv"])
    table = luna25_clinical_table(luna25, patients, patient_col=patient_col, label_col=label_col)
    out = Path(data["clinical_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    table.to_csv(tmp, index=False)
    tmp.replace(out)
    return table, out


def summary(table: pd.DataFrame, *, label_col: str) -> str:
    """Counts only (no IDs)."""
    sex = table["sex"].astype("string").fillna("<missing>").value_counts().to_dict()
    age = table["age"]
    return "\n".join(
        [
            f"{len(table)} patients, {int(table[label_col].sum())} with a malignant nodule",
            f"age: {int(age.isna().sum())} missing; range {age.min():.0f}-{age.max():.0f}",
            f"{SEX_COL} values (map them in data.values.sex): {sex}",
        ]
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write the LUNA25 clinical table (age, sex).")
    parser.add_argument("--config", default="configs/clinical_luna25.yaml", help="YAML config")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    table, path = build(cfg)
    print(summary(table, label_col=cfg["data"]["label_col"]))
    print(f"Written: {path}")


if __name__ == "__main__":
    main()
