import numpy as np
import pandas as pd
import pytest

shap = pytest.importorskip("shap")

from sklearn.ensemble import GradientBoostingClassifier  # noqa: E402

from lungrisk.explain.shap_utils import global_importance, tree_shap  # noqa: E402


def test_informative_feature_ranks_first():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"signal": rng.normal(size=300), "noise": rng.normal(size=300)})
    y = (X["signal"] + 0.1 * rng.normal(size=300) > 0).astype(int)
    model = GradientBoostingClassifier(random_state=0).fit(X, y)

    explanation = tree_shap(model, X, seed=0, max_samples=100)
    assert explanation.values.shape[0] == 100
    importance = global_importance(explanation)
    assert importance.index[0] == "signal"
    assert importance["signal"] > importance["noise"]
