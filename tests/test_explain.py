"""SHAP core (lungrisk.explain.tabular): grouping, importance, additivity."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from lungrisk.clinical.features import feature_groups
from lungrisk.clinical.model import build_pipeline
from lungrisk.explain.tabular import explain_pipeline, global_importance, group_columns
from lungrisk.fusion.stacking import build_meta_model, logit

pytest.importorskip("shap")


@pytest.fixture
def table():
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame(
        {
            "signal": rng.normal(size=n),
            "noise": rng.normal(size=n),
            "cat": rng.choice(["x", "y", "z"], size=n),
        }
    )
    df.loc[:20, "noise"] = np.nan
    df.loc[30:40, "cat"] = np.nan
    y = (1.5 * df["signal"] + (df["cat"] == "x") + rng.normal(size=n) > 0.3).astype(int)
    return df, y.to_numpy()


def clinical_pipe(df, y, model_type="logistic_regression"):
    cfg = {
        "seed": 0,
        "features": {"numeric": ["signal", "noise"], "categorical": ["cat"]},
        "model": {
            "type": model_type,
            "params": {"n_estimators": 30} if model_type == "xgboost" else {},
        },
    }
    return build_pipeline(cfg).fit(df, y)


def test_group_columns_sums_derived_columns_in_order():
    values = pd.DataFrame(
        {"num__b": [1.0, 2.0], "num__a": [0.5, 0.5], "num__missingindicator_b": [0.25, -1.0]},
        index=["p1", "p2"],
    )
    before = values.copy()
    groups = {"num__b": "b", "num__a": "a", "num__missingindicator_b": "b"}
    out = group_columns(values, groups)
    assert list(out.columns) == ["b", "a"]
    assert out.loc["p1", "b"] == 1.25 and out.loc["p2", "b"] == 1.0
    assert list(out.index) == ["p1", "p2"]
    pd.testing.assert_frame_equal(values, before)
    with pytest.raises(ValueError, match="No feature group"):
        group_columns(values, {"num__a": "a"})


def test_global_importance():
    values = pd.DataFrame({"a": [1.0, -3.0], "b": [0.5, 0.5]})
    imp = global_importance(values)
    assert list(imp.index) == ["a", "b"]
    assert imp["a"] == 2.0 and imp.name == "mean_abs_shap"
    with pytest.raises(ValueError, match="NaN"):
        global_importance(values.assign(a=[1.0, np.nan]))
    with pytest.raises(ValueError, match="No SHAP"):
        global_importance(values.iloc[:0])


def test_logistic_regression_shap_is_coef_times_centered_input(table):
    df, y = table
    pipe = clinical_pipe(df, y)
    bg, X = df.iloc[:200], df.iloc[200:]
    out = explain_pipeline(pipe, bg, X)
    pre, lr = pipe[:-1], pipe[-1]
    xt, bgt = pre.transform(X), pre.transform(bg)
    expected = (xt - bgt.mean()) * lr.coef_[0]
    np.testing.assert_allclose(out.values.to_numpy(), expected.to_numpy(), atol=1e-10)
    np.testing.assert_allclose(out.base_value + out.values.sum(axis=1), pipe.decision_function(X))
    assert list(out.values.index) == list(X.index)


@pytest.mark.parametrize("model_type", ["logistic_regression", "xgboost"])
def test_grouped_values_add_up_and_rank_the_signal_first(table, model_type):
    if model_type == "xgboost":
        pytest.importorskip("xgboost")
    df, y = table
    pipe = clinical_pipe(df, y, model_type)
    groups = feature_groups(pipe.named_steps["preprocess"])
    out = explain_pipeline(pipe, df.iloc[:200], df.iloc[200:], groups=groups)
    assert list(out.values.columns) == ["signal", "noise", "cat"]
    prob = pipe.predict_proba(df.iloc[200:])[:, 1]
    np.testing.assert_allclose(out.base_value + out.values.sum(axis=1), logit(prob), atol=1e-4)
    assert global_importance(out.values).index[0] == "signal"


def test_fusion_meta_model_explained_per_input():
    rng = np.random.default_rng(1)
    y = (rng.random(400) < 0.4).astype(int)
    X = pd.DataFrame(
        {
            "prob_clinical": 1 / (1 + np.exp(-(2 * y - 1 + rng.normal(size=400)))),
            "prob_ct": rng.uniform(0.05, 0.95, size=400),  # uninformative input
        }
    )
    pipe = build_meta_model({"type": "logistic_regression"}, seed=0).fit(X, y)
    groups = {"prob_clinical": "clinical", "prob_ct": "ct"}
    out = explain_pipeline(pipe, X.iloc[:300], X.iloc[300:], groups=groups)
    assert list(out.values.columns) == ["clinical", "ct"]
    imp = global_importance(out.values)
    assert imp["clinical"] > 5 * imp["ct"]


def test_explain_pipeline_rejects_bad_input(table):
    df, y = table
    pipe = clinical_pipe(df, y)
    with pytest.raises(ValueError, match="empty"):
        explain_pipeline(pipe, df.iloc[:0], df)
    other = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression())])
    numeric = df[["signal"]]
    other.fit(numeric, y)
    explain_pipeline(other, numeric.iloc[:50], numeric.iloc[50:60])  # any LR pipeline works
    from sklearn.ensemble import RandomForestClassifier

    rf = Pipeline([("scale", StandardScaler()), ("model", RandomForestClassifier(n_estimators=5))])
    rf.fit(numeric, y)
    with pytest.raises(TypeError, match="RandomForestClassifier"):
        explain_pipeline(rf, numeric.iloc[:50], numeric.iloc[50:60])
