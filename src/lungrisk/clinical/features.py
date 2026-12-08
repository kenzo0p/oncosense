"""Stage 1 features: the input schema (fields, coding, range checks) and preprocessing.

Schema
------
Every Stage 1 table is mapped to these field names and codings (``lungrisk.clinical.data``
does the mapping from a dataset's own columns, set in config). The coding follows the
predictors of PLCOm2012 (Tammemägi MC, et al. Selection criteria for lung-cancer
screening. N Engl J Med. 2013;368(8):728-736. doi:10.1056/NEJMoa1211776): the race groups
and the six education levels are those of the paper's Table 2 (coefficients and sources in
``configs/plcom2012.yaml``).

* ``age`` (years), ``bmi`` (kg/m^2)
* ``sex``: male / female
* ``race_ethnicity``: see :data:`RACE_ETHNICITY_LEVELS` (``other`` has no PLCOm2012 term)
* ``education``: level 1-6, see :data:`EDUCATION_LEVELS`
* ``copd``, ``personal_cancer_history``, ``family_history_lung_cancer`` (first-degree
  relative): 0 / 1
* ``smoking_status``: never / former / current
* ``cigarettes_per_day``, ``smoking_duration`` (years smoked), ``years_since_quitting``
  (0 for current smokers)
* derived: ``pack_years`` (``lungrisk.clinical.transforms``)

:func:`validate_schema` checks codings, logical consistency (non-negative values, smoking
history consistent with status and age) and the allowed ranges from config
(``schema.ranges``; every bound needs a source, CLAUDE.md). Messages give counts, never
patient values.

Preprocessing
-------------
The preprocessor is always used inside a ``Pipeline`` with the model, so every statistic
(medians, means, category sets) is learned from training patients only.

Tests in ``tests/test_clinical_features.py`` and ``tests/test_clinical_schema.py``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MISSING_CATEGORY = "missing"

# --- schema ---------------------------------------------------------------------------

RACE_ETHNICITY_LEVELS = (
    "white",
    "black",
    "hispanic",
    "asian",
    "american_indian_alaska_native",
    "native_hawaiian_pacific_islander",
    "other",
)
# Six ordinal levels, as used by PLCOm2012 (Tammemägi et al., N Engl J Med 2013; see the
# module docstring).
EDUCATION_LEVELS = {
    1: "less than high-school graduate",
    2: "high-school graduate",
    3: "post-high-school training other than college",
    4: "some college",
    5: "college graduate",
    6: "postgraduate or professional degree",
}
SMOKING_STATUS_LEVELS = ("never", "former", "current")
EVER_SMOKER = ("former", "current")


@dataclass(frozen=True)
class SchemaField:
    name: str
    kind: str  # numeric | binary | category | level
    description: str
    levels: tuple[Any, ...] = ()
    unit: str | None = None


SCHEMA: tuple[SchemaField, ...] = (
    SchemaField("age", "numeric", "Age", unit="years"),
    SchemaField("sex", "category", "Sex", levels=("male", "female")),
    SchemaField("race_ethnicity", "category", "Race / ethnicity", levels=RACE_ETHNICITY_LEVELS),
    SchemaField("education", "level", "Education level", levels=tuple(EDUCATION_LEVELS)),
    SchemaField("bmi", "numeric", "Body-mass index", unit="kg/m^2"),
    SchemaField("copd", "binary", "COPD (chronic bronchitis or emphysema)"),
    SchemaField("personal_cancer_history", "binary", "Personal history of cancer"),
    SchemaField("family_history_lung_cancer", "binary", "Lung cancer in a first-degree relative"),
    SchemaField("smoking_status", "category", "Smoking status", levels=SMOKING_STATUS_LEVELS),
    SchemaField("cigarettes_per_day", "numeric", "Cigarettes per day", unit="cigarettes"),
    SchemaField("smoking_duration", "numeric", "Years smoked", unit="years"),
    SchemaField("years_since_quitting", "numeric", "Years since quitting", unit="years"),
)
FIELDS: dict[str, SchemaField] = {f.name: f for f in SCHEMA}
SMOKING_AMOUNT_FIELDS = ("cigarettes_per_day", "smoking_duration")
OUT_OF_RANGE_ACTIONS = ("raise", "drop")


class SchemaError(ValueError):
    """The table does not follow the Stage 1 schema."""


def _numeric(s: pd.Series, name: str) -> pd.Series:
    try:
        out = pd.to_numeric(s, errors="raise").astype(float)
    except (ValueError, TypeError) as exc:
        raise SchemaError(f"'{name}' has non-numeric values") from exc
    if np.isinf(out).any():
        raise SchemaError(f"'{name}' has infinite values")
    return out


def _coerce_field(s: pd.Series, field: SchemaField) -> pd.Series:
    """One field in its schema coding (missing values stay NaN)."""
    name = field.name
    if field.kind == "category":
        out = s.map(lambda v: np.nan if pd.isna(v) else str(v)).astype(object)
        bad = sorted(set(out.dropna()) - set(field.levels))
        if bad:
            raise SchemaError(
                f"'{name}' has values outside {list(field.levels)}: {bad[:10]} "
                "(map them with data.values in the config)"
            )
        return out
    if field.kind == "binary" and s.map(lambda v: isinstance(v, bool | np.bool_)).any():
        s = s.map(lambda v: float(v) if isinstance(v, bool | np.bool_) else v)
    out = _numeric(s, name)
    present = out.dropna()
    if field.kind == "binary" and not present.isin([0, 1]).all():
        raise SchemaError(f"'{name}' must be 0 or 1 (map coded values with data.values)")
    if field.kind == "level" and not present.isin(field.levels).all():
        raise SchemaError(f"'{name}' must be one of the levels {list(field.levels)}")
    if field.kind == "numeric" and (present < 0).any():
        raise SchemaError(f"'{name}' has {int((present < 0).sum())} negative value(s)")
    return out


def _range_violations(df: pd.DataFrame, ranges: Mapping[str, Sequence[Any]]) -> dict[str, Any]:
    violations: dict[str, Any] = {}
    for field in SCHEMA:
        if field.kind != "numeric" or field.name not in df.columns:
            continue
        values = df[field.name]
        if values.isna().all():
            continue
        bounds = ranges.get(field.name)
        if bounds is None or len(bounds) != 2 or any(b is None for b in bounds):
            raise SchemaError(
                f"schema.ranges.{field.name} needs a [low, high] pair with a cited source "
                "before data with this field can be used (CLAUDE.md: no invented constants)"
            )
        low, high = (float(b) for b in bounds)
        if low > high:
            raise SchemaError(f"schema.ranges.{field.name}: low {low} > high {high}")
        violations[field.name] = ((values < low) | (values > high)).to_numpy()
    return violations


def _logic_violations(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Smoking history that contradicts the smoking status or the age."""
    has = set(df.columns)
    out: dict[str, np.ndarray] = {}
    if "smoking_status" not in has:
        return out
    status = df["smoking_status"]
    never, current = status == "never", status == "current"
    ever = status.isin(EVER_SMOKER)
    for col in [*SMOKING_AMOUNT_FIELDS, "years_since_quitting"]:
        if col in has:
            out[f"never smoker with {col} > 0"] = (never & (df[col] > 0)).to_numpy()
    for col in SMOKING_AMOUNT_FIELDS:
        if col in has:
            out[f"ever smoker with {col} = 0"] = (ever & (df[col] == 0)).to_numpy()
    if "years_since_quitting" in has:
        out["current smoker with years_since_quitting > 0"] = (
            current & (df["years_since_quitting"] > 0)
        ).to_numpy()
    if {"age", "smoking_duration", "years_since_quitting"} <= has:
        # Smoking started at age >= 0: duration + years since quitting <= age.
        total = df["smoking_duration"] + df["years_since_quitting"].fillna(0)
        out["smoking_duration + years_since_quitting > age"] = (total > df["age"]).to_numpy()
    return out


def validate_schema(
    df: pd.DataFrame,
    *,
    ranges: Mapping[str, Sequence[Any]] | None,
    out_of_range: str = "raise",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Check the schema fields present in ``df``; return ``(checked copy, report)``.

    * Codings: categories within their levels, 0/1 flags, education level 1-6, numbers
      finite and non-negative. Always raise :class:`SchemaError`.
    * Current smokers with a missing ``years_since_quitting`` get 0 (by definition).
    * Ranges (``ranges``: field -> [low, high], from config ``schema.ranges``) and logical
      consistency: rows that fail are dropped (``out_of_range="drop"``) or raise. With
      ``ranges=None`` (no ``schema`` section) only codings and logic are checked.
    * ``report``: number of rows failing each check and rows dropped (no patient values).

    Columns that are not schema fields are passed through unchanged. ``df`` is not
    modified.
    """
    if out_of_range not in OUT_OF_RANGE_ACTIONS:
        raise ValueError(f"schema.out_of_range must be one of {OUT_OF_RANGE_ACTIONS}")
    out = df.copy()
    for field in SCHEMA:
        if field.name in out.columns:
            out[field.name] = _coerce_field(out[field.name], field)
    if {"smoking_status", "years_since_quitting"} <= set(out.columns):
        fill = (out["smoking_status"] == "current") & out["years_since_quitting"].isna()
        out.loc[fill, "years_since_quitting"] = 0.0

    checks = _logic_violations(out)
    if ranges is not None:
        checks.update(
            {f"{k} outside schema.ranges": v for k, v in _range_violations(out, ranges).items()}
        )
    counts = {name: int(np.sum(mask)) for name, mask in checks.items() if np.any(mask)}
    failing = np.zeros(len(out), dtype=bool)
    for mask in checks.values():
        failing |= np.asarray(mask, dtype=bool)
    if failing.any() and out_of_range == "raise":
        detail = "; ".join(f"{k}: {v} row(s)" for k, v in counts.items())
        raise SchemaError(f"{int(failing.sum())} row(s) fail the schema checks ({detail})")
    out = out.loc[~failing].reset_index(drop=True)
    return out, {"failed_checks": counts, "rows_dropped": int(failing.sum()), "rows": len(out)}


def build_preprocessor(
    numeric: Sequence[str],
    categorical: Sequence[str],
    *,
    missing_indicator: bool = True,
) -> ColumnTransformer:
    """Numeric: median impute (+ optional missing-indicator columns), standardise.
    Categorical: explicit ``"missing"`` category, one-hot (unseen categories -> all zeros).

    Output is a pandas DataFrame with stable feature names (used by SHAP in Stage 4).
    """
    transformers = []
    if numeric:
        num = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median", add_indicator=missing_indicator)),
                ("scale", StandardScaler()),
            ]
        )
        transformers.append(("num", num, list(numeric)))
    if categorical:
        cat = Pipeline(
            [
                ("impute", SimpleImputer(strategy="constant", fill_value=MISSING_CATEGORY)),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat, list(categorical)))
    if not transformers:
        raise ValueError("At least one numeric or categorical feature is required")

    return ColumnTransformer(transformers, remainder="drop").set_output(transform="pandas")


def feature_groups(preprocessor: ColumnTransformer) -> dict[str, str]:
    """Map every output column of a *fitted* preprocessor to the input feature it came from.

    ``num__age`` and ``num__missingindicator_age`` -> ``age``; ``cat__sex_F`` -> ``sex``.
    Stage 4 sums SHAP values over these groups to get one value per clinical feature.
    Built from the fitted imputer / encoder state, not by parsing names, and checked
    against ``get_feature_names_out()``.
    """
    expected: dict[str, str] = {}

    def add(column: str, feature: str) -> None:
        if column in expected:
            raise ValueError(f"Output column {column!r} is ambiguous between input features")
        expected[column] = feature

    for name, transformer, columns in preprocessor.transformers_:
        columns = list(columns)
        if name == "num":
            for col in columns:
                add(f"num__{col}", col)
            indicator = transformer.named_steps["impute"].indicator_
            if indicator is not None:
                for idx in indicator.features_:
                    add(f"num__missingindicator_{columns[idx]}", columns[idx])
        elif name == "cat":
            encoder = transformer.named_steps["onehot"]
            for col, categories in zip(columns, encoder.categories_, strict=True):
                for category in categories:
                    add(f"cat__{col}_{category}", col)
        elif not (name == "remainder" and transformer == "drop"):
            raise ValueError(f"Unexpected transformer {name!r} in the preprocessor")

    out = [str(c) for c in preprocessor.get_feature_names_out()]
    if sorted(out) != sorted(expected):
        raise ValueError(
            "Preprocessor output columns do not match the expected feature groups: "
            f"unexpected {sorted(set(out) - set(expected))}, "
            f"missing {sorted(set(expected) - set(out))}"
        )
    return {c: expected[c] for c in out}
