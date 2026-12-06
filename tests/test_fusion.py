import numpy as np
import pandas as pd
import pytest

from lungrisk.common.splits import PatientLeakageError
from lungrisk.fusion.merge import merge_modalities
from lungrisk.fusion.stacking import PROB_CLIP, build_meta_model, combine_predictions, logit


@pytest.fixture
def clinical():
    return pd.DataFrame({"pid": ["a", "b", "c"], "age": [60, 70, 55]})


@pytest.fixture
def imaging():
    return pd.DataFrame({"pid": ["b", "a", "d"], "ct_score": [0.2, 0.9, 0.5]})


def test_inner_join_aligns_by_patient(clinical, imaging):
    out = merge_modalities(clinical, imaging, patient_col="pid")
    assert sorted(out.pid) == ["a", "b"]
    assert out.set_index("pid").loc["a", "ct_score"] == 0.9
    assert out.set_index("pid").loc["b", "age"] == 70


def test_left_join_keeps_all_clinical(clinical, imaging):
    out = merge_modalities(clinical, imaging, patient_col="pid", how="left")
    assert sorted(out.pid) == ["a", "b", "c"]
    assert out.set_index("pid")["ct_score"].isna()["c"]


def test_duplicate_patients_rejected(clinical, imaging):
    dup = pd.concat([imaging, imaging.iloc[[0]]])
    with pytest.raises(ValueError, match="duplicate"):
        merge_modalities(clinical, dup, patient_col="pid")


def test_column_clash_rejected(clinical):
    with pytest.raises(ValueError, match="clash"):
        merge_modalities(clinical, clinical.copy(), patient_col="pid")


def test_missing_key_rejected(clinical):
    with pytest.raises(KeyError):
        merge_modalities(clinical, pd.DataFrame({"x": [1]}), patient_col="pid")


# --- stacking transforms (lungrisk.fusion.stacking) ---------------------------------


def test_logit_values_and_clipping():
    out = logit([0.5, 0.25, 0.0, 1.0])
    assert out[0] == 0.0
    assert out[1] == pytest.approx(np.log(1 / 3))
    assert np.isfinite(out).all()
    assert out[2] == pytest.approx(np.log(PROB_CLIP / (1 - PROB_CLIP)))
    assert out[3] == pytest.approx(-out[2])


def test_logit_keeps_shape_and_does_not_modify_input():
    frame = pd.DataFrame({"a": [0.2, 0.7], "b": [0.5, 0.9]})
    before = frame.copy()
    assert logit(frame).shape == (2, 2)
    pd.testing.assert_frame_equal(frame, before)


@pytest.mark.parametrize(("bad", "match"), [([0.2, np.nan], "NaN"), ([0.2, 1.1], r"\[0, 1\]")])
def test_logit_rejects_bad_input(bad, match):
    with pytest.raises(ValueError, match=match):
        logit(bad)


def pred_frame(ids, splits, labels, probs):
    return pd.DataFrame({"pid": ids, "split": splits, "y": labels, "prob": probs})


@pytest.fixture
def stage_preds():
    clin = pred_frame(
        ["a", "b", "c", "d"], ["oof", "oof", "test", "test"], [0, 1, 1, 0], [0.1, 0.8, 0.7, 0.2]
    )
    ct = pred_frame(
        ["d", "b", "a", "e"], ["test", "oof", "oof", "test"], [0, 1, 0, 1], [0.3, 0.9, 0.2, 0.6]
    )
    return {"clinical": clin, "ct": ct}


def test_combine_predictions_inner_joins_and_aligns(stage_preds):
    before = {k: v.copy() for k, v in stage_preds.items()}
    out = combine_predictions(stage_preds, patient_col="pid", label_col="y")
    assert list(out.columns) == ["pid", "split", "y", "prob_clinical", "prob_ct"]
    assert out["pid"].tolist() == ["a", "b", "d"]  # c: no CT, e: no clinical
    assert out["split"].tolist() == ["oof", "oof", "test"]
    assert out.set_index("pid").loc["d", "prob_ct"] == 0.3
    assert out.set_index("pid").loc["d", "prob_clinical"] == 0.2
    for k in stage_preds:
        pd.testing.assert_frame_equal(stage_preds[k], before[k])


def test_combine_predictions_rejects_label_disagreement(stage_preds):
    stage_preds["ct"].loc[stage_preds["ct"].pid == "b", "y"] = 0
    with pytest.raises(ValueError, match="different labels"):
        combine_predictions(stage_preds, patient_col="pid", label_col="y")


def test_combine_predictions_rejects_split_disagreement(stage_preds):
    stage_preds["ct"].loc[stage_preds["ct"].pid == "d", "split"] = "oof"
    with pytest.raises(PatientLeakageError, match="different patient splits"):
        combine_predictions(stage_preds, patient_col="pid", label_col="y")


def test_combine_predictions_needs_two_unique_inputs(stage_preds):
    with pytest.raises(ValueError, match="at least two"):
        combine_predictions({"clinical": stage_preds["clinical"]}, patient_col="pid", label_col="y")
    dup = pd.concat([stage_preds["ct"], stage_preds["ct"].iloc[[0]]])
    with pytest.raises(ValueError, match="more than once"):
        combine_predictions({**stage_preds, "ct": dup}, patient_col="pid", label_col="y")


def test_combine_predictions_with_no_shared_patients(stage_preds):
    other = pred_frame(["x"], ["oof"], [1], [0.5])
    out = combine_predictions({**stage_preds, "ct": other}, patient_col="pid", label_col="y")
    assert out.empty


def test_meta_model_is_logistic_regression_on_logits():
    rng = np.random.default_rng(0)
    y = (rng.random(300) < 0.4).astype(int)
    X = pd.DataFrame(
        {
            "prob_a": 1 / (1 + np.exp(-(1.5 * y - 0.7 + rng.normal(size=300)))),
            "prob_b": rng.random(300),  # uninformative
        }
    )
    model = build_meta_model({"type": "logistic_regression", "params": {}}, seed=0).fit(X, y)
    coef = model.named_steps["model"].coef_[0]
    assert coef[0] > 0.5 and abs(coef[1]) < 0.3
    assert list(model.feature_names_in_) == ["prob_a", "prob_b"]
    p = model.predict_proba(X)[:, 1]
    assert ((p > 0) & (p < 1)).all()


@pytest.mark.parametrize(
    ("cfg", "match"),
    [
        ({"type": "xgboost"}, "Unknown fusion model.type"),
        ({"type": "logistic_regression", "params": {"random_state": 1}}, "random_state"),
    ],
)
def test_meta_model_config_errors(cfg, match):
    with pytest.raises(ValueError, match=match):
        build_meta_model(cfg, seed=0)
