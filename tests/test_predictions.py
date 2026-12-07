import os

import numpy as np
import pandas as pd
import pytest

from lungrisk.common.config import ConfigError
from lungrisk.common.predictions import (
    OOF,
    TEST,
    check_against_split,
    check_predictions,
    latest_predictions,
    load_predictions,
    make_predictions,
    prediction_path,
    predictions_dir,
    run_name_from_prediction_path,
    save_predictions,
)
from lungrisk.common.splits import PatientLeakageError

COLS = {"patient_col": "pid", "label_col": "y"}


@pytest.fixture
def preds():
    return pd.DataFrame(
        {
            "pid": ["0012", "0013", "A1", "A2"],
            "split": [OOF, OOF, TEST, TEST],
            "y": [0, 1, 1, 0],
            "prob": [0.1, 0.8, 0.6, 0.0],
        }
    )


@pytest.fixture
def split_table():
    return pd.DataFrame(
        {"pid": ["0012", "0013", "A1", "A2", "B9"], "split": ["train"] * 2 + ["test"] * 3}
    )


def test_save_load_round_trip_keeps_ids_as_text(tmp_path, preds):
    path = save_predictions(preds, tmp_path / "sub" / "run_ct.csv", **COLS)
    out = load_predictions(path, **COLS)
    assert out["pid"].tolist() == ["0012", "0013", "A1", "A2"]  # not 12, 13
    assert list(out.columns) == ["pid", "split", "y", "prob"]
    np.testing.assert_allclose(out["prob"], preds["prob"])
    assert out["y"].dtype.kind == "i"


def test_save_does_not_modify_input(tmp_path, preds):
    before = preds.copy()
    save_predictions(preds.assign(extra=1), tmp_path / "p.csv", **COLS)
    pd.testing.assert_frame_equal(preds, before)


def test_make_predictions_builds_valid_table(preds):
    out = make_predictions(np.array([12, 13]), OOF, [0, 1], [0.2, 0.7], **COLS)
    assert out["pid"].tolist() == ["12", "13"]
    assert out["split"].tolist() == [OOF, OOF]
    check_predictions(out, **COLS)


@pytest.mark.parametrize(
    ("change", "error", "match"),
    [
        (lambda d: d.drop(columns="prob"), KeyError, "prob"),
        (lambda d: d.assign(pid=["a", "a", "b", "c"]), ValueError, "one row per patient"),
        (lambda d: d.assign(pid=["a", None, "b", "c"]), ValueError, "missing patient"),
        (lambda d: d.assign(split=["oof", "val", "test", "test"]), ValueError, "'oof' or 'test'"),
        (lambda d: d.assign(split=["oof", None, "test", "test"]), ValueError, "'oof' or 'test'"),
        (lambda d: d.assign(y=[0, 2, 1, 0]), ValueError, "binary"),
        (lambda d: d.assign(y=[0, np.nan, 1, 0]), ValueError, "missing values"),
        (lambda d: d.assign(prob=[0.1, 1.2, 0.5, 0.5]), ValueError, r"\[0, 1\]"),
        (lambda d: d.assign(prob=[0.1, np.nan, 0.5, 0.5]), ValueError, "NaN"),
        (lambda d: d.assign(prob=[0.1, "x", 0.5, 0.5]), ValueError, r"\[0, 1\]"),
    ],
)
def test_check_predictions_rejects_bad_tables(preds, change, error, match):
    with pytest.raises(error, match=match):
        check_predictions(change(preds), **COLS)


def test_load_rejects_bad_file(tmp_path, preds):
    path = tmp_path / "bad.csv"
    preds.assign(prob=[0.1, 2.0, 0.5, 0.5]).to_csv(path, index=False)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        load_predictions(path, **COLS)


def test_check_against_split_accepts_matching_file(preds, split_table):
    check_against_split(preds, split_table, patient_col="pid")


def test_oof_row_for_a_test_patient_is_leakage(preds, split_table):
    leaky = preds.assign(split=[OOF, OOF, OOF, TEST])  # A1 is a test patient
    with pytest.raises(PatientLeakageError, match="1 test patient"):
        check_against_split(leaky, split_table, patient_col="pid")


def test_test_row_for_a_training_patient_is_refused(preds, split_table):
    wrong = preds.assign(split=[TEST, OOF, TEST, TEST])
    with pytest.raises(PatientLeakageError, match="different split"):
        check_against_split(wrong, split_table, patient_col="pid")


def test_patient_missing_from_split_is_refused(preds, split_table):
    with pytest.raises(ValueError, match="not in the shared split"):
        check_against_split(preds, split_table[split_table.pid != "A2"], patient_col="pid")


def touch(path, mtime=None):
    path.write_text("x")
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def test_latest_predictions_picks_newest_run_of_that_stage(tmp_path):
    touch(tmp_path / "20261201-090000_clinical_baseline_clinical.csv")
    newest = touch(tmp_path / "20261203-090000_clinical_xgb_clinical.csv", mtime=1)
    touch(tmp_path / "20261204-090000_ct_baseline_ct.csv")  # other stage
    touch(tmp_path / "notes_clinical.csv")  # not a run file
    touch(tmp_path / "20261205-090000_clinical.csv")  # no run name
    assert latest_predictions(tmp_path, "clinical") == newest


def test_latest_predictions_breaks_same_second_ties_by_mtime(tmp_path):
    second = touch(tmp_path / "20261203-090000_run_1_ct.csv", mtime=2_000_000_000)
    touch(tmp_path / "20261203-090000_run_ct.csv", mtime=1_000_000_000)
    assert latest_predictions(tmp_path, "ct") == second


def test_latest_predictions_without_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="train that stage"):
        latest_predictions(tmp_path, "ct")
    with pytest.raises(FileNotFoundError):
        latest_predictions(tmp_path / "missing", "ct")


def test_latest_predictions_of_a_named_run(tmp_path):
    luna = touch(tmp_path / "20261201-090000_clinical_luna25_clinical.csv")
    touch(tmp_path / "20261203-090000_clinical_baseline_clinical.csv")  # newer, other run
    touch(tmp_path / "20261204-090000_clinical_luna25_v2_clinical.csv")  # name only starts so
    touch(tmp_path / "20261205-090000_clinical_luna25_ct.csv")  # same run, other stage
    assert latest_predictions(tmp_path, "clinical", run_name="clinical_luna25") == luna
    newer = touch(tmp_path / "20261206-090000_clinical_luna25_clinical.csv")
    assert latest_predictions(tmp_path, "clinical", run_name="clinical_luna25") == newer
    with pytest.raises(FileNotFoundError, match="of run 'nodule'"):
        latest_predictions(tmp_path, "clinical", run_name="nodule")


def test_prediction_path_and_dir():
    assert (
        prediction_path("d", "20261203-090000_x", "ct").as_posix() == "d/20261203-090000_x_ct.csv"
    )
    assert predictions_dir({"paths": {"predictions_dir": "p"}}).as_posix() == "p"
    with pytest.raises(ConfigError, match="predictions_dir"):
        predictions_dir({"paths": {}})
    with pytest.raises(ConfigError, match="predictions_dir"):
        predictions_dir({})


def test_run_name_from_prediction_path(tmp_path):
    path = prediction_path(tmp_path, "20261206-153000_clinical_v2", "clinical")
    assert run_name_from_prediction_path(path, "clinical") == "20261206-153000_clinical_v2"
    assert run_name_from_prediction_path("x/r_ct_ct.csv", "ct") == "r_ct"
    for bad, stage in [("r_ct.csv", "clinical"), ("_ct.csv", "ct"), ("r_ct.txt", "ct")]:
        with pytest.raises(ValueError, match="not a"):
            run_name_from_prediction_path(bad, stage)
