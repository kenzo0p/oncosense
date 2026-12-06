"""SHAP explanations for tree-based tabular models (Stage 1 / Stage 3).

Source: Lundberg SM, Erion G, Chen H, et al. From local explanations to global
understanding with explainable AI for trees. Nat Mach Intell. 2020;2:56-67.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    import shap


def tree_shap(
    model: Any, X: pd.DataFrame, *, seed: int, max_samples: int | None = None
) -> shap.Explanation:
    """Explain ``model`` on ``X`` with ``shap.TreeExplainer`` (optionally subsampled)."""
    import shap  # heavy import; keep it local

    if max_samples is not None and len(X) > max_samples:
        X = X.sample(n=max_samples, random_state=seed)
    return shap.TreeExplainer(model)(X)


def global_importance(explanation: shap.Explanation) -> pd.Series:
    """Mean |SHAP value| per feature, sorted descending.

    For outputs with a class axis (n_samples, n_features, n_classes), the last class
    (the positive class for binary models) is used.
    """
    values = np.asarray(explanation.values)
    if values.ndim == 3:
        values = values[..., -1]
    return (
        pd.Series(np.abs(values).mean(axis=0), index=list(explanation.feature_names))
        .sort_values(ascending=False)
        .rename("mean_abs_shap")
    )
