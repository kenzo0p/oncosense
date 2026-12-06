"""Stage 1 feature preprocessing (imputation, scaling, one-hot encoding).

The preprocessor is always used inside a ``Pipeline`` with the model, so every statistic
(medians, means, category sets) is learned from training patients only, per CV fold.
Tests in ``tests/test_clinical_features.py``.
"""

from __future__ import annotations

from collections.abc import Sequence

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MISSING_CATEGORY = "missing"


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
