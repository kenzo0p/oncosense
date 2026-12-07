"""SHAP core (lungrisk.explain.tabular): grouping, importance, additivity."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from lungrisk.clinical.features import feature_groups
from lungrisk.clinical.model import build_pipeline
from lungrisk.explain.tabular import (
    explain_pipeline,
    format_feature_value,
    global_importance,
    group_columns,
    plot_waterfall,
    waterfall_steps,
)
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


# --- per-patient waterfall --------------------------------------------------------------


def test_waterfall_steps_add_up_from_the_base_value():
    values = pd.Series({"age": 0.5, "sex": -0.2, "bmi": 0.05, "copd": -0.01})
    before = values.copy()
    steps = waterfall_steps(values, -1.0, max_display=10)
    assert list(steps["label"]) == ["copd", "bmi", "sex", "age"]  # largest |value| on top
    assert steps["start"].iloc[0] == -1.0
    assert steps["end"].iloc[-1] == pytest.approx(-1.0 + values.sum())
    np.testing.assert_allclose(steps["end"] - steps["start"], steps["value"])
    np.testing.assert_allclose(steps["start"].iloc[1:], steps["end"].iloc[:-1])
    pd.testing.assert_series_equal(values, before)


def test_waterfall_groups_the_smallest_features():
    values = pd.Series({"a": 1.0, "b": -0.8, "c": 0.1, "d": -0.05, "e": 0.02})
    steps = waterfall_steps(values, 0.0, max_display=2)
    assert list(steps["label"]) == ["3 other features", "b", "a"]
    assert steps["value"].iloc[0] == pytest.approx(0.1 - 0.05 + 0.02)
    assert steps["end"].iloc[-1] == pytest.approx(values.sum())


def test_waterfall_labels_carry_the_patients_values():
    values = pd.Series({"age": 0.3, "sex": 0.1, "noise": -0.2})
    features = pd.Series({"age": 67.0, "sex": "male", "noise": np.nan})
    steps = waterfall_steps(values, 0.0, feature_values=features)
    assert set(steps["label"]) == {"age = 67", "sex = male", "noise = missing"}


@pytest.mark.parametrize(
    ("value", "text"),
    [(np.nan, "missing"), (None, "missing"), (0.123456, "0.123"), ("x", "x"), (3, "3")],
)
def test_format_feature_value(value, text):
    assert format_feature_value(value) == text


def test_waterfall_rejects_bad_input():
    with pytest.raises(ValueError, match="No SHAP values"):
        waterfall_steps(pd.Series(dtype=float), 0.0)
    with pytest.raises(ValueError, match="finite"):
        waterfall_steps(pd.Series({"a": np.nan}), 0.0)
    with pytest.raises(ValueError, match="finite"):
        waterfall_steps(pd.Series({"a": 1.0}), np.inf)
    with pytest.raises(ValueError, match="max_display"):
        waterfall_steps(pd.Series({"a": 1.0}), 0.0, max_display=0)


def test_plot_waterfall_writes_a_png(tmp_path):
    values = pd.Series({f"f{i}": v for i, v in enumerate([0.4, -0.3, 0.2, -0.1, 0.05])})
    path = plot_waterfall(
        values, -0.5, tmp_path / "w" / "p.png", title="t", max_display=3, note="a note"
    )
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_plot_waterfall_writes_a_png_to_a_file_object(tmp_path):
    import io

    buf = io.BytesIO()
    values = pd.Series({"age": 0.4, "bmi": -0.2})
    out = plot_waterfall(values, -1.0, buf, title="t", feature_values=pd.Series({"age": 70}))
    assert out is buf and buf.getvalue().startswith(b"\x89PNG\r\n\x1a\n")
    assert list(tmp_path.iterdir()) == []  # nothing written to disk
