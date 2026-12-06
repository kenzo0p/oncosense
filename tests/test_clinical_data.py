import numpy as np
import pandas as pd
import pytest

from lungrisk.clinical.data import load_clinical_table, prepare_clinical_frame

COLS = dict(patient_col="pid", label_col="y")


def raw():
    return pd.DataFrame(
        {
            "pid": ["a", "b", "c"],
            "y": [0, 1, 0],
            "age": ["60", 70, np.nan],
            "sex": [0, 1, np.nan],
            "cpd": [20, 10, 0],
            "yrs": [10, 30, 5],
            "unused": [1, 2, 3],
        }
    )


def test_selects_and_types_columns():
    out = prepare_clinical_frame(raw(), **COLS, numeric=["age"], categorical=["sex"])
    assert list(out.columns) == ["pid", "y", "age", "sex"]
    assert out["age"].dtype == float
    assert out["age"].tolist()[:2] == [60.0, 70.0]
    assert np.isnan(out["age"].iloc[2])
    assert out["sex"].tolist()[:2] == ["0", "1"]  # numeric codes become category strings
    assert pd.isna(out["sex"].iloc[2])  # missing stays missing (imputed later, per fold)
    assert out["y"].dtype.kind == "i"


def test_input_not_mutated():
    df = raw()
    before = df.copy()
    prepare_clinical_frame(
        df,
        **COLS,
        numeric=["age", "pack_years"],
        categorical=["sex"],
        pack_years_from={"cigarettes_per_day": "cpd", "years_smoked": "yrs"},
    )
    pd.testing.assert_frame_equal(df, before)


def test_derives_pack_years():
    out = prepare_clinical_frame(
        raw(),
        **COLS,
        numeric=["pack_years"],
        categorical=[],
        pack_years_from={"cigarettes_per_day": "cpd", "years_smoked": "yrs"},
    )
    assert out["pack_years"].tolist() == [10.0, 15.0, 0.0]


def test_pack_years_name_clash():
    df = raw().assign(pack_years=1.0)
    with pytest.raises(ValueError, match="already exists"):
        prepare_clinical_frame(
            df,
            **COLS,
            numeric=["pack_years"],
            categorical=[],
            pack_years_from={"cigarettes_per_day": "cpd", "years_smoked": "yrs"},
        )


@pytest.mark.parametrize(
    ("mutate", "kwargs", "exc", "match"),
    [
        (None, dict(numeric=[], categorical=[]), ValueError, "No features"),
        (None, dict(numeric=["age"], categorical=["age"]), ValueError, "both numeric"),
        (None, dict(numeric=["age", "age"], categorical=[]), ValueError, "Duplicate"),
        (None, dict(numeric=["y"], categorical=[]), ValueError, "leakage"),
        (None, dict(numeric=["nope"], categorical=[]), KeyError, "nope"),
        (lambda d: d.assign(pid=["a", "a", "c"]), {}, ValueError, "one row per patient"),
        (lambda d: d.assign(pid=["a", None, "c"]), {}, ValueError, "missing patient"),
        (lambda d: d.assign(y=[0, 2, 1]), {}, ValueError, "binary"),
        (lambda d: d.assign(y=[0, np.nan, 1]), {}, ValueError, "missing values"),
        (lambda d: d.assign(age=["60", "old", 1]), {}, ValueError, "non-numeric"),
        (lambda d: d.assign(age=[1.0, np.inf, 2.0]), {}, ValueError, "infinite"),
    ],
)
def test_rejects_bad_input(mutate, kwargs, exc, match):
    df = mutate(raw()) if mutate else raw()
    kwargs = {"numeric": ["age"], "categorical": ["sex"], **kwargs}
    with pytest.raises(exc, match=match):
        prepare_clinical_frame(df, **COLS, **kwargs)


def test_category_codes_agree_across_types():
    # int-coded with NaN (floats), plain ints and strings must give the same categories
    variants = [[0.0, 1.0, np.nan], [0, 1, 1], ["0", "1", "1"], [np.int64(0), 1, 1]]
    outs = [
        prepare_clinical_frame(raw().assign(sex=v), **COLS, numeric=[], categorical=["sex"])
        for v in variants
    ]
    for out in outs:
        assert out["sex"].tolist()[:2] == ["0", "1"]
    keep = prepare_clinical_frame(
        raw().assign(sex=[0.5, "M", 2.0]), **COLS, numeric=[], categorical=["sex"]
    )
    assert keep["sex"].tolist() == ["0.5", "M", "2"]


@pytest.mark.parametrize("values", [[None, None, None], [None, np.nan, "1"]])
def test_missing_categories_are_nan_whatever_their_form(values):
    # An all-None column (e.g. a one-row API request with null) must not stay None.
    df = raw().assign(sex=pd.Series(values, dtype=object))
    before = df.copy()
    out = prepare_clinical_frame(df, **COLS, numeric=[], categorical=["sex"])
    for i, v in enumerate(values):
        if v is None or v is np.nan:
            assert out["sex"].iloc[i] is not None and np.isnan(out["sex"].iloc[i])
    pd.testing.assert_frame_equal(df, before)  # input not modified


def test_missing_categories_are_imputed_as_missing():
    # None and NaN must reach the model as the same "missing" category, never as unknown
    from lungrisk.clinical.features import MISSING_CATEGORY, build_preprocessor

    fit = prepare_clinical_frame(
        raw().assign(sex=["0", np.nan, "1"]), **COLS, numeric=[], categorical=["sex"]
    )
    pre = build_preprocessor([], ["sex"]).fit(fit[["sex"]])
    for missing in (None, np.nan):
        one_row = raw().head(1).assign(sex=pd.Series([missing], dtype=object))
        row = prepare_clinical_frame(one_row, **COLS, numeric=[], categorical=["sex"])
        encoded = pre.transform(row[["sex"]]).iloc[0]
        assert encoded[f"cat__sex_{MISSING_CATEGORY}"] == 1.0
        assert encoded.sum() == 1.0


def test_load_csv_and_parquet(tmp_path):
    df = raw().drop(columns="age")  # parquet needs one type per column
    df.to_csv(tmp_path / "t.csv", index=False)
    assert load_clinical_table(tmp_path / "t.csv").shape == df.shape
    pytest.importorskip("pyarrow")
    df.to_parquet(tmp_path / "t.parquet")
    assert load_clinical_table(tmp_path / "t.parquet").shape == df.shape


def test_load_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="data/raw"):
        load_clinical_table(tmp_path / "missing.csv")
    (tmp_path / "t.xlsx").write_text("x")
    with pytest.raises(ValueError, match="Unsupported"):
        load_clinical_table(tmp_path / "t.xlsx")
