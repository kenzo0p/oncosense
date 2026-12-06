import numpy as np
import pandas as pd
import pytest

from lungrisk.common.tables import patient_ids_as_text, read_table, schema_summary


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


# --- schema_summary -------------------------------------------------------------------


def schema_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "pid": ["0001", "0001", "0002", "0003"],
            "age": [61.0, np.nan, 70.0, 55.0],
            "sex": ["F", "F", "M", None],
            "label": [0, 1, 0, 0],
            "uid": ["1.2.1", "1.2.2", "1.2.3", "1.2.4"],
            "flag": [True, False, True, True],
        }
    )


def test_schema_summary_describes_every_column():
    df = schema_frame()
    copy = df.copy()
    out = schema_summary(df, hide_values=["pid"]).set_index("column")
    assert list(out.index) == list(df.columns)
    assert out.loc["age", "n_missing"] == 1 and out.loc["age", "pct_missing"] == 25.0
    assert (out.loc["age", "min"], out.loc["age", "max"]) == (55.0, 70.0)
    assert out.loc["sex", "values"] == "F, M" and out.loc["sex", "n_unique"] == 2
    assert out.loc["label", "values"] == "0, 1"
    floats = schema_summary(pd.DataFrame({"z": [-228.0, -228.0, -235.0]}))
    assert floats.loc[0, "values"] == ""  # repeated coordinates: range only, no values
    assert floats.loc[0, "min"] == -235.0
    assert pd.isna(out.loc["flag", "min"])  # booleans get no numeric range
    pd.testing.assert_frame_equal(df, copy)  # not mutated


def test_schema_summary_never_lists_ids():
    out = schema_summary(schema_frame(), hide_values=["pid"]).set_index("column")
    assert out.loc["pid", "values"] == ""  # hidden, although its values repeat
    assert out.loc["uid", "values"] == ""  # every value distinct: not listed
    capped = schema_summary(schema_frame(), max_categories=1).set_index("column")
    assert capped.loc["sex", "values"] == ""  # more categories than allowed


def test_schema_summary_hides_the_range_of_hidden_numeric_columns():
    df = pd.DataFrame({"study_date": [20000102, 20010110], "x": [1, 2]})
    out = schema_summary(df, hide_values=["study_date"]).set_index("column")
    assert out.loc["study_date", ["min", "max"]].isna().all()
    assert out.loc["x", "max"] == 2


def test_schema_summary_of_empty_and_all_missing_columns():
    out = schema_summary(pd.DataFrame({"a": pd.Series([], dtype=float)}))
    assert out.loc[0, "n_missing"] == 0 and out.loc[0, "pct_missing"] == 0.0
    out = schema_summary(pd.DataFrame({"a": [np.nan, np.nan]}))
    assert out.loc[0, "pct_missing"] == 100.0 and pd.isna(out.loc[0, "min"])
    assert out.loc[0, "values"] == ""
