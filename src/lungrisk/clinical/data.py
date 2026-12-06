"""Load and validate the Stage 1 clinical table.

Expected input: one row per patient, with a patient ID column, a binary label column
(1 = lung cancer, 0 = no lung cancer, as defined by the chosen dataset) and the feature
columns listed in ``configs/clinical.yaml``.

The data source is set in config (``data``), so a new dataset needs no code changes:

* ``source``: ``synthetic`` (the development cohort of ``lungrisk.clinical.synthetic``,
  already in schema names) or ``table`` (any CSV / Parquet file).
* ``columns``: schema field (or ``patient_col`` / ``label_col``) -> column in the table.
* ``values``: schema field -> ``{value in the table: schema value}`` for coded fields.
* ``derive``: ``bmi_from`` ``{weight, height, units}`` and ``years_since_quitting_from``
  ``{age_at_quit}``.

:func:`load_source_table` applies them and checks the result against the schema
(``lungrisk.clinical.features.validate_schema``). Tests in ``tests/test_clinical_data.py``
and ``tests/test_clinical_schema.py``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lungrisk.clinical.features import FIELDS, validate_schema
from lungrisk.clinical.transforms import pack_years
from lungrisk.common.log import get_logger
from lungrisk.common.tables import read_table
from lungrisk.common.validation import check_patient_table

logger = get_logger(__name__)

PACK_YEARS_COL = "pack_years"
SOURCES = ("synthetic", "table")

# Exact unit definitions (not medical constants): international avoirdupois pound and
# inch. Source: NIST Special Publication 811 (2008), Guide for the Use of the
# International System of Units (SI), Appendix B.
KG_PER_POUND = 0.45359237
METRES_PER_INCH = 0.0254


def load_clinical_table(path: str | Path, *, patient_col: str | None = None) -> pd.DataFrame:
    """Read a CSV or Parquet file (``patient_col``, if given, is read as text)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Clinical table not found at {path}. Put the dataset under data/raw/ and set "
            "data.clinical_path in configs/clinical.yaml."
        )
    return read_table(path, patient_col=patient_col)


def _category_string(value: object) -> str:
    # A NaN turns an int-coded column into floats (0 -> 0.0); map whole-number floats
    # back to the int form so 0, 0.0 and "0" are the same category at train and predict.
    if isinstance(value, float | np.floating) and float(value).is_integer():
        return str(int(value))
    return str(value)


def _as_category_strings(s: pd.Series) -> pd.Series:
    """Categories as Python strings (0, 0.0 and "0" agree); every missing value is NaN.

    None (JSON null, a Parquet null) must become NaN too: the imputer only treats NaN as
    missing, so a None would otherwise be encoded as an unknown category.
    """
    return s.map(lambda v: np.nan if pd.isna(v) else _category_string(v)).astype(object)


def prepare_clinical_frame(
    df: pd.DataFrame,
    *,
    patient_col: str,
    label_col: str,
    numeric: Sequence[str],
    categorical: Sequence[str],
    pack_years_from: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Validate the raw table and return ``[patient, label, *numeric, *categorical]``.

    Args:
        df: Raw clinical table, one row per patient.
        patient_col: Patient ID column.
        label_col: Binary outcome column (0/1).
        numeric: Numeric feature columns.
        categorical: Categorical feature columns.
        pack_years_from: Optional ``{"cigarettes_per_day": col, "years_smoked": col}``;
            adds a derived ``pack_years`` column (list it in ``numeric`` to use it).

    The input frame is never modified.
    """
    numeric, categorical = list(numeric), list(categorical)
    features = numeric + categorical
    if not features:
        raise ValueError(
            "No features configured: set features.numeric / features.categorical "
            "in configs/clinical.yaml"
        )
    both = sorted(set(numeric) & set(categorical))
    if both:
        raise ValueError(f"Columns listed as both numeric and categorical: {both}")
    if len(set(features)) != len(features):
        raise ValueError("Duplicate feature names in config")
    if {patient_col, label_col} & set(features):
        raise ValueError("patient/label columns must not be used as features (leakage)")

    out = df.copy()
    if pack_years_from is not None:
        if PACK_YEARS_COL in out.columns:
            raise ValueError(f"'{PACK_YEARS_COL}' already exists; cannot also derive it")
        cpd_col = pack_years_from["cigarettes_per_day"]
        years_col = pack_years_from["years_smoked"]
        for col in (cpd_col, years_col):
            if col not in out.columns:
                raise KeyError(f"pack_years_from column '{col}' not in table")
        out[PACK_YEARS_COL] = pack_years(
            pd.to_numeric(out[cpd_col], errors="raise"),
            pd.to_numeric(out[years_col], errors="raise"),
        )

    missing = [c for c in [patient_col, label_col, *features] if c not in out.columns]
    if missing:
        raise KeyError(f"Columns missing from clinical table: {missing}")

    check_patient_table(out, patient_col=patient_col, label_col=label_col, table="Clinical table")

    for col in numeric:
        try:
            out[col] = pd.to_numeric(out[col], errors="raise").astype(float)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Numeric feature '{col}' has non-numeric values") from exc
        if np.isinf(out[col]).any():
            raise ValueError(f"Numeric feature '{col}' has infinite values")
    for col in categorical:
        out[col] = _as_category_strings(out[col])

    out[label_col] = out[label_col].astype(int)
    return out[[patient_col, label_col, *features]].reset_index(drop=True)


# --- data source -> schema ------------------------------------------------------------


def _recode(s: pd.Series, mapping: Mapping[Any, Any]) -> pd.Series:
    """Replace coded values; keys match by their text form (1, 1.0 and "1" agree)."""
    table = {_category_string(k): v for k, v in mapping.items()}
    return s.map(lambda v: v if pd.isna(v) else table.get(_category_string(v), v))


def _derive_bmi(out: pd.DataFrame, spec: Mapping[str, Any]) -> pd.Series:
    units = spec.get("units")
    weight = pd.to_numeric(out[spec["weight"]], errors="raise").astype(float)
    height = pd.to_numeric(out[spec["height"]], errors="raise").astype(float)
    if units == "imperial":  # pounds, inches
        kg, metres = weight * KG_PER_POUND, height * METRES_PER_INCH
    elif units == "metric":  # kilograms, centimetres
        kg, metres = weight, height / 100
    else:
        raise ValueError("data.derive.bmi_from.units must be 'imperial' or 'metric'")
    bmi = kg / metres**2  # body-mass index: weight (kg) / height (m) squared
    return bmi.where(metres > 0)


def map_to_schema(df: pd.DataFrame, data_cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Rename (``columns``), recode (``values``) and derive fields; returns a copy."""
    columns = {k: v for k, v in (data_cfg.get("columns") or {}).items() if v is not None}
    targets = list(columns)
    unknown = sorted(set(targets) - set(FIELDS) - {data_cfg["patient_col"], data_cfg["label_col"]})
    if unknown:
        raise KeyError(f"data.columns: {unknown} are not schema fields (see features.SCHEMA)")
    absent = sorted(c for c in columns.values() if c not in df.columns)
    if absent:
        raise KeyError(f"data.columns names column(s) not in the table: {absent}")
    out = df.rename(columns={v: k for k, v in columns.items()})
    for field, mapping in (data_cfg.get("values") or {}).items():
        if not mapping:
            continue
        if field not in out.columns:
            raise KeyError(f"data.values.{field}: no such column after renaming")
        out[field] = _recode(out[field], mapping)

    derive = data_cfg.get("derive") or {}
    if derive.get("bmi_from"):
        if "bmi" in out.columns:
            raise ValueError("The table has a bmi column; do not also derive it")
        out["bmi"] = _derive_bmi(out, derive["bmi_from"])
    if derive.get("years_since_quitting_from"):
        if "years_since_quitting" in out.columns:
            raise ValueError("The table has years_since_quitting; do not also derive it")
        quit_age = pd.to_numeric(
            out[derive["years_since_quitting_from"]["age_at_quit"]], errors="raise"
        ).astype(float)
        status = out["smoking_status"]
        years = pd.to_numeric(out["age"], errors="raise").astype(float) - quit_age
        out["years_since_quitting"] = np.where(
            status == "former", years, np.where(status == "current", 0.0, np.nan)
        )
    return out


def _source(data_cfg: Mapping[str, Any]) -> str:
    source = data_cfg.get("source", "table")
    if source not in SOURCES:
        raise ValueError(f"data.source must be one of {SOURCES}, got {source!r}")
    return source


def read_source_table(cfg: Mapping[str, Any]) -> pd.DataFrame:
    """The configured table as stored (patient IDs read as text), before mapping."""
    data_cfg = cfg["data"]
    source = _source(data_cfg)
    path = data_cfg.get("clinical_path")
    if not path:
        raise ValueError("Set data.clinical_path in the Stage 1 config")
    if source == "synthetic" and not Path(path).is_file():
        raise FileNotFoundError(
            f"Synthetic cohort not found at {path}; create it with `make synthetic-clinical`"
        )
    columns = data_cfg.get("columns") or {}
    id_col = columns.get(data_cfg["patient_col"]) or data_cfg["patient_col"]
    return load_clinical_table(path, patient_col=id_col)


def load_source_table(
    cfg: Mapping[str, Any], df: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The Stage 1 table in schema names, checked: ``(table, report)``.

    Reads ``data.clinical_path`` (:func:`read_source_table`), or takes ``df`` as stored
    (e.g. in tests), maps it to the schema (:func:`map_to_schema`) and validates it
    (``schema.ranges``, ``schema.out_of_range``). ``df`` is not modified.
    """
    data_cfg = cfg["data"]
    _source(data_cfg)
    if df is None:
        df = read_source_table(cfg)
    schema_cfg = cfg.get("schema")
    mapped = map_to_schema(df, data_cfg)
    checked, report = validate_schema(
        mapped,
        ranges=None if schema_cfg is None else (schema_cfg.get("ranges") or {}),
        out_of_range=(schema_cfg or {}).get("out_of_range", "raise"),
    )
    if report["rows_dropped"]:
        logger.warning(
            "Dropped %d row(s) failing schema checks: %s",
            report["rows_dropped"],
            report["failed_checks"],
        )
    return checked, report
