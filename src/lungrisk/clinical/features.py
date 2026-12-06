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
