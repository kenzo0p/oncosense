"""Stage 1 schema checks (features.validate_schema) and source mapping (data.map_to_schema,
data.load_source_table). Synthetic values only; the ranges here are arbitrary test
bounds, not clinical limits."""

import numpy as np
import pandas as pd
import pytest

from lungrisk.clinical.data import (
    KG_PER_POUND,
    METRES_PER_INCH,
    load_source_table,
    map_to_schema,
    read_source_table,
)
from lungrisk.clinical.features import SCHEMA, SchemaError, validate_schema

# Arbitrary test bounds (wide enough for ROWS); not the configured clinical ranges.
RANGES = {
    "age": [40, 90],
    "bmi": [10, 70],
    "cigarettes_per_day": [1, 100],
    "smoking_duration": [1, 70],
    "years_since_quitting": [0, 40],
}
ROWS = [
    {
        "age": 60,
        "sex": "male",
        "race_ethnicity": "white",
        "education": 3,
        "bmi": 27.0,
        "copd": 0,
        "personal_cancer_history": 0,
        "family_history_lung_cancer": 1,
        "smoking_status": "former",
        "cigarettes_per_day": 20,
        "smoking_duration": 30,
        "years_since_quitting": 5,
    },
    {
        "age": 70,
        "sex": "female",
        "race_ethnicity": "black",
        "education": 5,
        "bmi": 22.5,
        "copd": 1,
        "personal_cancer_history": 1,
        "family_history_lung_cancer": 0,
        "smoking_status": "current",
        "cigarettes_per_day": 15,
        "smoking_duration": 45,
        "years_since_quitting": 0,
    },
]


def frame(*changes):
    """ROWS with per-row changes, e.g. frame({}, {"bmi": 99})."""
    rows = [dict(r) for r in ROWS]
    for row, change in zip(rows, changes, strict=False):
        row.update(change)
    return pd.DataFrame(rows)


def test_schema_lists_every_requested_field():
    assert [f.name for f in SCHEMA] == list(ROWS[0])


def test_valid_table_passes_unchanged_and_is_not_mutated():
    df = frame().assign(patient_id=["A", "B"], extra=[1, 2])
    before = df.copy()
    out, report = validate_schema(df, ranges=RANGES)
    pd.testing.assert_frame_equal(df, before)
    assert report == {"failed_checks": {}, "rows_dropped": 0, "rows": 2}
    assert list(out.columns) == list(df.columns)  # non-schema columns pass through
    assert out["extra"].tolist() == [1, 2]
    assert out["age"].dtype == float and out["sex"].tolist() == ["male", "female"]


def test_only_present_fields_are_checked():
    out, _ = validate_schema(pd.DataFrame({"age": [60], "other": ["x"]}), ranges=RANGES)
    assert out["age"].tolist() == [60.0]


def test_empty_table():
    out, report = validate_schema(frame().iloc[:0], ranges=RANGES)
    assert out.empty and report["rows"] == 0


def test_missing_values_are_allowed():
    out, report = validate_schema(frame({"bmi": np.nan, "sex": None}), ranges=RANGES)
    assert np.isnan(out.loc[0, "bmi"]) and pd.isna(out.loc[0, "sex"])
    assert report["rows_dropped"] == 0


def test_current_smoker_without_years_since_quitting_gets_zero():
    df = frame({}, {"years_since_quitting": np.nan})
    out, _ = validate_schema(df, ranges=RANGES)
    assert out.loc[1, "years_since_quitting"] == 0
    assert np.isnan(df.loc[1, "years_since_quitting"])  # input untouched


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"sex": "M"}, "sex"),
        ({"race_ethnicity": "martian"}, "race_ethnicity"),
        ({"smoking_status": "ex"}, "smoking_status"),
        ({"copd": 2}, "0 or 1"),
        ({"education": 7}, "levels"),
        ({"education": 2.5}, "levels"),
        ({"bmi": "heavy"}, "non-numeric"),
        ({"bmi": np.inf}, "infinite"),
        ({"cigarettes_per_day": -1}, "negative"),
    ],
)
def test_bad_codings_raise(change, match):
    with pytest.raises(SchemaError, match=match):
        validate_schema(frame(change), ranges=RANGES)


def test_boolean_flags_are_accepted():
    out, _ = validate_schema(frame({"copd": True}, {"copd": False}), ranges=RANGES)
    assert out["copd"].tolist() == [1.0, 0.0]


@pytest.mark.parametrize(
    ("change", "check"),
    [
        (
            {"smoking_status": "never", "years_since_quitting": 0},
            "never smoker with cigarettes_per_day > 0",
        ),
        ({"cigarettes_per_day": 0}, "ever smoker with cigarettes_per_day = 0"),
        ({"smoking_status": "current"}, "current smoker with years_since_quitting > 0"),
        ({"smoking_duration": 58}, "smoking_duration + years_since_quitting > age"),
        ({"bmi": 99}, "bmi outside schema.ranges"),
        ({"age": 30}, "age outside schema.ranges"),
    ],
)
def test_failing_rows_raise_or_are_dropped(change, check):
    df = frame(change)
    with pytest.raises(SchemaError, match="1 row"):
        validate_schema(df, ranges=RANGES)
    out, report = validate_schema(df, ranges=RANGES, out_of_range="drop")
    assert report["failed_checks"][check] == 1
    assert report["rows_dropped"] == 1 and report["rows"] == 1
    assert out["age"].tolist() == [70.0] and out.index.tolist() == [0]


def test_error_messages_hold_counts_not_values():
    with pytest.raises(SchemaError) as exc:
        validate_schema(frame({"bmi": 61.37}, {"bmi": 63.91}), ranges={**RANGES, "bmi": [10, 60]})
    assert "2 row(s)" in str(exc.value)
    assert "61.37" not in str(exc.value) and "63.91" not in str(exc.value)


def test_unset_range_bound_refuses_to_run():
    for bad in ({**RANGES, "bmi": [None, None]}, {k: v for k, v in RANGES.items() if k != "bmi"}):
        with pytest.raises(SchemaError, match=r"schema\.ranges\.bmi needs .* cited source"):
            validate_schema(frame(), ranges=bad)


def test_unset_range_is_fine_when_the_field_is_all_missing():
    df = frame({"bmi": np.nan}, {"bmi": np.nan})
    validate_schema(df, ranges={**RANGES, "bmi": [None, None]})


def test_inverted_range_and_unknown_action():
    with pytest.raises(SchemaError, match="low"):
        validate_schema(frame(), ranges={**RANGES, "age": [90, 40]})
    with pytest.raises(ValueError, match="out_of_range"):
        validate_schema(frame(), ranges=RANGES, out_of_range="ignore")


def test_without_ranges_only_codings_and_logic_are_checked():
    out, _ = validate_schema(frame({"bmi": 99}), ranges=None)
    assert out.loc[0, "bmi"] == 99
    with pytest.raises(SchemaError, match="ever smoker"):
        validate_schema(frame({"cigarettes_per_day": 0}), ranges=None)


# --- map_to_schema ---------------------------------------------------------------------

DATA_CFG = {"patient_col": "patient_id", "label_col": "label"}


def raw_table():
    """A table in a dataset's own names and codes (all invented for the test)."""
    return pd.DataFrame(
        {
            "pid": ["A", "B"],
            "cancer": [0, 1],
            "AGE": [60, 70],
            "GENDER": [1, 2],
            "SMK": [1, 2],
            "CPD": [20, 15],
            "SMKYRS": [30, 45],
            "QUITAGE": [55, np.nan],
            "WT_LB": [180.0, 130.0],
            "HT_IN": [70.0, 64.0],
        }
    )


MAPPING = {
    **DATA_CFG,
    "columns": {
        "patient_id": "pid",
        "label": "cancer",
        "age": "AGE",
        "sex": "GENDER",
        "smoking_status": "SMK",
        "cigarettes_per_day": "CPD",
        "smoking_duration": "SMKYRS",
        "bmi": None,  # not in this table; derived below
    },
    "values": {"sex": {1: "male", 2: "female"}, "smoking_status": {"1": "former", 2.0: "current"}},
    "derive": {
        "bmi_from": {"weight": "WT_LB", "height": "HT_IN", "units": "imperial"},
        "years_since_quitting_from": {"age_at_quit": "QUITAGE"},
    },
}


def test_map_to_schema_renames_recodes_and_derives():
    raw = raw_table()
    before = raw.copy()
    out = map_to_schema(raw, MAPPING)
    pd.testing.assert_frame_equal(raw, before)
    assert out["patient_id"].tolist() == ["A", "B"] and out["label"].tolist() == [0, 1]
    assert out["sex"].tolist() == ["male", "female"]
    assert out["smoking_status"].tolist() == ["former", "current"]
    expected_bmi = 180 * KG_PER_POUND / (70 * METRES_PER_INCH) ** 2
    assert out.loc[0, "bmi"] == pytest.approx(expected_bmi)
    assert out["years_since_quitting"].tolist() == [5.0, 0.0]


def test_unit_constants_are_the_exact_definitions():
    assert KG_PER_POUND == 0.45359237 and METRES_PER_INCH == 0.0254


def test_metric_bmi_and_bad_heights():
    raw = pd.DataFrame({"w": [80.0, 70.0, np.nan], "h": [200.0, 0.0, 170.0]})
    cfg = {**DATA_CFG, "derive": {"bmi_from": {"weight": "w", "height": "h", "units": "metric"}}}
    bmi = map_to_schema(raw, cfg)["bmi"]
    assert bmi[0] == pytest.approx(20.0) and bmi[1:].isna().all()
    bad = {**DATA_CFG, "derive": {"bmi_from": {"weight": "w", "height": "h", "units": "stone"}}}
    with pytest.raises(ValueError, match="units"):
        map_to_schema(raw, bad)


def test_years_since_quitting_is_nan_for_never_smokers():
    raw = pd.DataFrame({"age": [60], "smoking_status": ["never"], "q": [np.nan]})
    cfg = {**DATA_CFG, "derive": {"years_since_quitting_from": {"age_at_quit": "q"}}}
    assert map_to_schema(raw, cfg)["years_since_quitting"].isna().all()


def test_unmapped_codes_are_left_for_the_schema_check():
    out = map_to_schema(raw_table().assign(GENDER=[1, 9]), MAPPING)
    assert out["sex"].tolist() == ["male", 9]
    with pytest.raises(SchemaError, match="sex"):
        validate_schema(out[["sex"]], ranges=None)


@pytest.mark.parametrize(
    ("cfg", "error", "match"),
    [
        ({**DATA_CFG, "columns": {"height": "HT_IN"}}, KeyError, "not schema fields"),
        ({**DATA_CFG, "columns": {"age": "AGE_YEARS"}}, KeyError, "not in the table"),
        ({**DATA_CFG, "values": {"race_ethnicity": {1: "white"}}}, KeyError, "no such column"),
        (
            {**DATA_CFG, "derive": {"bmi_from": {"weight": "WT_LB", "height": "HT_IN"}}},
            ValueError,
            "units",
        ),
    ],
)
def test_bad_mappings(cfg, error, match):
    with pytest.raises(error, match=match):
        map_to_schema(raw_table(), cfg)


def test_cannot_derive_a_column_that_exists():
    raw = raw_table().assign(bmi=25.0)
    with pytest.raises(ValueError, match="bmi"):
        map_to_schema(raw, {**DATA_CFG, "derive": MAPPING["derive"]})


def test_empty_mapping_is_identity():
    raw = raw_table()
    pd.testing.assert_frame_equal(map_to_schema(raw, DATA_CFG), raw)


# --- load_source_table -----------------------------------------------------------------


def test_load_source_table_maps_and_validates(tmp_path):
    path = tmp_path / "raw.csv"
    raw_table().to_csv(path, index=False)
    cfg = {
        "data": {**MAPPING, "source": "table", "clinical_path": str(path)},
        "schema": {"ranges": RANGES, "out_of_range": "drop"},
    }
    table, report = load_source_table(cfg)
    assert report == {"failed_checks": {}, "rows_dropped": 0, "rows": 2}
    assert table["patient_id"].tolist() == ["A", "B"]
    assert {"age", "bmi", "years_since_quitting"} <= set(table.columns)
    # the ID column is read as text even when its values look numeric
    raw_table().assign(pid=["007", "008"]).to_csv(path, index=False)
    assert read_source_table(cfg)["pid"].tolist() == ["007", "008"]


def test_load_source_table_drops_or_raises_per_config():
    df = raw_table().assign(AGE=[60, 20])
    cfg = {"data": {**MAPPING, "source": "table"}, "schema": {"ranges": RANGES}}
    with pytest.raises(SchemaError, match="1 row"):
        load_source_table(cfg, df)
    cfg["schema"]["out_of_range"] = "drop"
    table, report = load_source_table(cfg, df)
    assert table["patient_id"].tolist() == ["A"] and report["rows_dropped"] == 1


def test_load_source_table_errors(tmp_path):
    with pytest.raises(ValueError, match=r"data\.source"):
        load_source_table({"data": {**DATA_CFG, "source": "nlst"}}, raw_table())
    with pytest.raises(ValueError, match="clinical_path"):
        load_source_table({"data": {**DATA_CFG, "source": "table"}})
    missing = {"data": {**DATA_CFG, "source": "synthetic", "clinical_path": str(tmp_path / "x")}}
    with pytest.raises(FileNotFoundError, match="make synthetic-clinical"):
        load_source_table(missing)
