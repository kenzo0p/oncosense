import numpy as np
import pandas as pd
import pytest

from lungrisk.common.tables import patient_ids_as_text, read_table


def test_csv_keeps_leading_zeros_in_patient_ids(tmp_path):
    (tmp_path / "t.csv").write_text("pid,label\n0012,1\n7,0\n")
    df = read_table(tmp_path / "t.csv", patient_col="pid")
    assert df["pid"].tolist() == ["0012", "7"]
    assert df["label"].tolist() == [1, 0]  # other columns still parsed normally


def test_parquet_numeric_ids_become_text(tmp_path):
    pytest.importorskip("pyarrow")
    pd.DataFrame({"pid": [12, 7], "label": [1, 0]}).to_parquet(tmp_path / "t.parquet")
    assert read_table(tmp_path / "t.parquet", patient_col="pid")["pid"].tolist() == ["12", "7"]


def test_missing_ids_stay_missing():
    out = patient_ids_as_text(pd.Series(["a", None, np.nan, 3]))
    assert out.tolist()[0] == "a" and out.tolist()[3] == "3"
    assert out.isna().tolist() == [False, True, True, False]


def test_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_table(tmp_path / "missing.csv")
    (tmp_path / "t.xlsx").write_text("x")
    with pytest.raises(ValueError, match="Unsupported"):
        read_table(tmp_path / "t.xlsx")
