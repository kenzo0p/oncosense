import numpy as np
import pandas as pd
import pytest

from lungrisk.common.splits import (
    PatientLeakageError,
    assert_no_patient_overlap,
    patient_kfold,
    patient_labels,
    patient_train_test_split,
)


def test_train_test_split_has_no_patient_overlap(cohort):
    train, test = patient_train_test_split(
        cohort, patient_col="patient_id", test_size=0.2, seed=0, label_col="label"
    )
    assert set(train.patient_id).isdisjoint(test.patient_id)
    assert len(train) + len(test) == len(cohort)  # no rows lost or duplicated
    assert test.patient_id.nunique() == 40  # 20% of 200 patients, not of rows


def test_split_is_stratified_on_patient_label(cohort):
    _, test = patient_train_test_split(
        cohort, patient_col="patient_id", test_size=0.25, seed=1, label_col="label"
    )
    overall = patient_labels(cohort, patient_col="patient_id", label_col="label").mean()
    test_rate = patient_labels(test, patient_col="patient_id", label_col="label").mean()
    assert test_rate == pytest.approx(overall, abs=0.03)


def test_split_is_deterministic_and_order_independent(cohort):
    kwargs = dict(patient_col="patient_id", test_size=0.2, seed=7, label_col="label")
    _, test_a = patient_train_test_split(cohort, **kwargs)
    shuffled = cohort.sample(frac=1, random_state=99)
    _, test_b = patient_train_test_split(shuffled, **kwargs)
    assert set(test_a.patient_id) == set(test_b.patient_id)
    _, test_c = patient_train_test_split(cohort, **{**kwargs, "seed": 8})
    assert set(test_a.patient_id) != set(test_c.patient_id)


def test_inconsistent_patient_label_rejected():
    df = pd.DataFrame({"patient_id": ["a", "a", "b", "c"], "label": [0, 1, 0, 1]})
    with pytest.raises(ValueError, match="more than one"):
        patient_train_test_split(
            df, patient_col="patient_id", test_size=0.5, seed=0, label_col="label"
        )


def test_missing_patient_id_rejected():
    df = pd.DataFrame({"patient_id": ["a", None, "b"], "label": [0, 1, 0]})
    with pytest.raises(ValueError, match="missing"):
        patient_train_test_split(df, patient_col="patient_id", test_size=0.5, seed=0)


def test_overlap_detected():
    a = pd.DataFrame({"pid": [1, 2, 3]})
    b = pd.DataFrame({"pid": [3, 4]})
    with pytest.raises(PatientLeakageError, match="1 patient"):
        assert_no_patient_overlap(a, b, patient_col="pid")
    assert_no_patient_overlap(a, pd.DataFrame({"pid": [9]}), patient_col="pid")


@pytest.mark.parametrize("label_col", ["label", None])
def test_kfold_covers_every_row_once_without_leakage(cohort, label_col):
    seen = []
    folds = list(
        patient_kfold(cohort, patient_col="patient_id", n_splits=5, seed=0, label_col=label_col)
    )
    assert len(folds) == 5
    for train_idx, val_idx in folds:
        train_ids = set(cohort.iloc[train_idx].patient_id)
        val_ids = set(cohort.iloc[val_idx].patient_id)
        assert train_ids.isdisjoint(val_ids)
        assert len(train_idx) + len(val_idx) == len(cohort)
        seen.extend(val_idx)
    assert sorted(seen) == list(range(len(cohort)))


def test_kfold_is_deterministic(cohort):
    def val_sets(seed):
        return [
            tuple(np.sort(v))
            for _, v in patient_kfold(cohort, patient_col="patient_id", n_splits=4, seed=seed)
        ]

    assert val_sets(0) == val_sets(0)
    assert val_sets(0) != val_sets(1)
