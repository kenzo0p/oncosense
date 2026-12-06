import pytest
from sklearn.linear_model import LogisticRegression

from lungrisk.clinical.model import build_estimator, build_pipeline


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
