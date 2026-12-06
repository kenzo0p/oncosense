import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from lungrisk.clinical.model import (
    PlattCalibrated,
    build_estimator,
    build_pipeline,
    fit_pipeline,
    margin,
    model_specs,
    recalibrate,
    sample_weights,
)


def test_logistic_regression_seeded():
    est = build_estimator({"type": "logistic_regression", "params": {"C": 0.5}}, seed=3)
    assert isinstance(est, LogisticRegression)
    assert est.C == 0.5
    assert est.random_state == 3


def test_xgboost_seeded():
    pytest.importorskip("xgboost")
    est = build_estimator({"type": "xgboost", "params": {"n_estimators": 5}}, seed=3)
    assert est.get_params()["random_state"] == 3
    assert est.get_params()["n_estimators"] == 5


def test_random_state_in_params_rejected():
    with pytest.raises(ValueError, match="seed"):
        build_estimator({"type": "logistic_regression", "params": {"random_state": 1}}, seed=3)


def test_unknown_model_rejected():
    with pytest.raises(ValueError, match="Unknown"):
        build_estimator({"type": "svm"}, seed=0)


def test_pipeline_fits_and_predicts_probabilities(clinical_df, clinical_cfg):
    cols = ["num_signal", "num_noise", "cat_a"]
    pipe = build_pipeline(clinical_cfg).fit(clinical_df[cols], clinical_df["label"])
    proba = pipe.predict_proba(clinical_df[cols])[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()


def test_mlp_seeded_with_tuple_layers():
    from sklearn.neural_network import MLPClassifier

    est = build_estimator({"type": "mlp", "params": {"hidden_layer_sizes": [8, 4]}}, seed=3)
    assert isinstance(est, MLPClassifier)
    assert est.hidden_layer_sizes == (8, 4) and est.random_state == 3


def test_model_specs_from_models_or_legacy_model():
    specs = model_specs({"models": {"logistic_regression": None, "big": {"type": "xgboost"}}})
    assert specs == {
        "logistic_regression": {"type": "logistic_regression", "params": {}},
        "big": {"type": "xgboost", "params": {}},
    }
    legacy = model_specs({"model": {"type": "mlp", "params": {"alpha": 1}}})
    assert legacy == {"mlp": {"type": "mlp", "params": {"alpha": 1}}}


@pytest.mark.parametrize(
    ("cfg", "match"),
    [
        ({}, "models"),
        ({"models": {"svm": {}}}, "unknown type"),
        ({"models": {"lr_recalibrated": {"type": "logistic_regression"}}}, "must not end"),
    ],
)
def test_model_specs_errors(cfg, match):
    with pytest.raises(ValueError, match=match):
        model_specs(cfg)


def test_build_pipeline_needs_a_spec_when_several_models(clinical_cfg):
    cfg = {k: v for k, v in clinical_cfg.items() if k != "model"}
    cfg["models"] = {"logistic_regression": {}, "mlp": {}}
    with pytest.raises(ValueError, match="Several"):
        build_pipeline(cfg)
    assert build_pipeline(cfg, {"type": "mlp", "params": {}}).named_steps["model"].random_state == 7


def test_balanced_sample_weights():
    y = np.array([0, 0, 0, 1])
    w = sample_weights(y, "balanced")
    np.testing.assert_allclose(w, [4 / 6, 4 / 6, 4 / 6, 2.0])  # n / (2 * n_class)
    assert w[y == 0].sum() == pytest.approx(w[y == 1].sum())
    assert sample_weights(y, None) is None
    with pytest.raises(ValueError, match="class_weight"):
        sample_weights(y, "smote")


def _imbalanced(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    y = (rng.random(n) < 1 / (1 + np.exp(-(X["a"] - 3)))).astype(int).to_numpy()
    return X, y


def _numeric_cfg(model_type="logistic_regression"):
    return {
        "seed": 0,
        "features": {"numeric": ["a", "b"], "categorical": []},
        "model": {"type": model_type, "params": {}},
    }


def test_class_weights_raise_the_predicted_risk():
    X, y = _imbalanced()
    plain = fit_pipeline(build_pipeline(_numeric_cfg()), X, y, None)
    weighted = fit_pipeline(build_pipeline(_numeric_cfg()), X, y, sample_weights(y, "balanced"))
    p_plain = plain.predict_proba(X)[:, 1].mean()
    p_weighted = weighted.predict_proba(X)[:, 1].mean()
    assert p_plain == pytest.approx(y.mean(), abs=0.01)  # unweighted LR is calibrated in sample
    assert p_weighted > 3 * p_plain


@pytest.mark.parametrize("model_type", ["logistic_regression", "xgboost", "mlp"])
def test_margin_is_the_log_odds(model_type):
    if model_type == "xgboost":
        pytest.importorskip("xgboost")
    X, y = _imbalanced(n=500)
    pipe = build_pipeline(_numeric_cfg(model_type)).fit(X, y)
    Z = pipe.named_steps["preprocess"].transform(X)
    p = pipe.predict_proba(X)[:, 1]
    np.testing.assert_allclose(
        1 / (1 + np.exp(-margin(pipe.named_steps["model"], Z))), p, rtol=1e-5, atol=1e-6
    )


def test_recalibration_restores_calibration_and_keeps_the_ranking():
    X, y = _imbalanced(n=6000)
    X_tr, y_tr, X_val, y_val = X[:3000], y[:3000], X[3000:], y[3000:]
    weighted = fit_pipeline(
        build_pipeline(_numeric_cfg()), X_tr, y_tr, sample_weights(y_tr, "balanced")
    )
    before = {
        k: v.copy()
        for k, v in vars(weighted.named_steps["model"]).items()
        if isinstance(v, np.ndarray)
    }
    calibrated = recalibrate(weighted, X_val, y_val)

    assert calibrated is not weighted and weighted.named_steps["model"] is not calibrated
    for k, v in before.items():  # the wrapped model is not refitted
        np.testing.assert_array_equal(getattr(weighted.named_steps["model"], k), v)
    p_w = weighted.predict_proba(X_val)[:, 1]
    p_c = calibrated.predict_proba(X_val)[:, 1]
    assert p_c.mean() == pytest.approx(y_val.mean(), abs=0.005)
    assert p_w.mean() > 3 * y_val.mean()
    assert roc_auc_score(y_val, p_c) == pytest.approx(roc_auc_score(y_val, p_w))  # monotone
    model = calibrated.named_steps["model"]
    assert isinstance(model, PlattCalibrated) and model.slope_ > 0
    assert model.predict(X_val.pipe(calibrated.named_steps["preprocess"].transform)).dtype == int


def test_platt_wrapper_survives_joblib(tmp_path):
    import joblib

    X, y = _imbalanced(n=1000)
    pipe = recalibrate(build_pipeline(_numeric_cfg()).fit(X, y), X, y)
    joblib.dump(pipe, tmp_path / "m.joblib")
    np.testing.assert_allclose(
        joblib.load(tmp_path / "m.joblib").predict_proba(X), pipe.predict_proba(X)
    )
