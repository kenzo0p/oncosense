import pandas as pd
import pytest

from lungrisk.fusion.merge import merge_modalities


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
