"""LUNA16 / LUNA25 annotation table loaders and counts (synthetic CSVs only)."""

import numpy as np
import pandas as pd
import pytest

from lungrisk.common.datasets import (
    LUNA25_COLS,
    load_luna16_annotations,
    load_luna16_candidates,
    load_luna25_table,
    luna16_counts,
    luna25_counts,
)

ANNOTATIONS = """seriesuid,coordX,coordY,coordZ,diameter_mm
1.3.6.1.4.1.14519.5.2.1.6279.6001.100225287222365663678666836860,-128.6994,-175.3193,-298.3875,5.651470635
1.3.6.1.4.1.14519.5.2.1.6279.6001.100225287222365663678666836860,103.7837,-211.9251,-227.1211,4.224708481
0123,69.63901724,-140.9445859,876.3744957,5.786347814
"""

CANDIDATES = """seriesuid,coordX,coordY,coordZ,class
1.3.6.1.4.1.14519.5.2.1.6279.6001.100225287222365663678666836860,-56.08,-67.85,-311.92,0
1.3.6.1.4.1.14519.5.2.1.6279.6001.100225287222365663678666836860,-128.7,-175.3,-298.4,1
0123,53.21,-244.41,-245.17,0
"""

HEADER = ",".join(LUNA25_COLS)
LUNA25 = f"""{HEADER}
000101,1.2.840.1.1,20000102,-90.5,40.25,-150.0,1,000101_1_20000102,000101_1,0,61,Male
000101,1.2.840.1.2,20010110,-91.0,41.00,-152.5,1,000101_1_20010110,000101_1,0,62,Male
000101,1.2.840.1.2,20010110,30.0,-20.00,-100.0,2,000101_2_20010110,000101_2,1,62,Male
000202,1.2.840.2.1,19990505,12.0,8.00,-60.0,1,000202_1_19990505,000202_1,0,,Female
"""


def write(tmp_path, text, name="table.csv"):
    path = tmp_path / name
    path.write_text(text)
    return path


def replace_cell(text: str, row: int, col: int, value: str) -> str:
    """Set one cell (0-based data row, column) of a small CSV string."""
    lines = text.strip("\n").split("\n")
    cells = lines[row + 1].split(",")
    cells[col] = value
    lines[row + 1] = ",".join(cells)
    return "\n".join(lines) + "\n"


def drop_column(text: str, col: int) -> str:
    lines = text.strip("\n").split("\n")
    return "\n".join(",".join(c for i, c in enumerate(r.split(",")) if i != col) for r in lines)


# --- LUNA16 ---------------------------------------------------------------------------


def test_luna16_annotations(tmp_path):
    path = write(tmp_path, ANNOTATIONS)
    before = path.read_bytes()
    df = load_luna16_annotations(path)
    assert len(df) == 3
    assert df["seriesuid"].tolist()[2] == "0123"  # IDs are text: leading zero kept
    assert df["seriesuid"].str.endswith("836860").sum() == 2  # long UID not mangled
    assert df[["coordX", "coordY", "coordZ", "diameter_mm"]].dtypes.eq(float).all()
    assert df.loc[0, "diameter_mm"] == pytest.approx(5.651470635)
    assert path.read_bytes() == before


def test_luna16_candidates(tmp_path):
    df = load_luna16_candidates(write(tmp_path, CANDIDATES))
    assert df["class"].tolist() == [0, 1, 0]
    assert df["class"].dtype == int
    assert df["seriesuid"].tolist()[2] == "0123"


def test_luna16_class_written_as_float_is_accepted(tmp_path):
    df = load_luna16_candidates(write(tmp_path, replace_cell(CANDIDATES, 1, 4, "1.0")))
    assert df["class"].tolist() == [0, 1, 0]


@pytest.mark.parametrize(
    ("loader", "text", "match"),
    [
        (load_luna16_annotations, drop_column(ANNOTATIONS, 4), "columns missing"),
        (load_luna16_annotations, replace_cell(ANNOTATIONS, 0, 2, ""), "coordY"),
        (load_luna16_annotations, replace_cell(ANNOTATIONS, 0, 1, "abc"), "coordX"),
        (load_luna16_annotations, replace_cell(ANNOTATIONS, 1, 3, "inf"), "coordZ"),
        (load_luna16_annotations, replace_cell(ANNOTATIONS, 0, 4, "0"), "positive"),
        (load_luna16_annotations, replace_cell(ANNOTATIONS, 0, 4, "-3"), "positive"),
        (load_luna16_annotations, replace_cell(ANNOTATIONS, 2, 0, ""), "without a seriesuid"),
        (load_luna16_candidates, drop_column(CANDIDATES, 4), "columns missing"),
        (load_luna16_candidates, replace_cell(CANDIDATES, 0, 4, "2"), "0 or 1"),
        (load_luna16_candidates, replace_cell(CANDIDATES, 0, 4, ""), "0 or 1"),
        (load_luna16_candidates, replace_cell(CANDIDATES, 0, 4, "0.5"), "0 or 1"),
        (load_luna16_candidates, replace_cell(CANDIDATES, 1, 3, "nan"), "coordZ"),
    ],
)
def test_luna16_bad_tables_are_rejected(tmp_path, loader, text, match):
    with pytest.raises((KeyError, ValueError), match=match):
        loader(write(tmp_path, text))


def test_missing_files(tmp_path):
    for loader in (load_luna16_annotations, load_luna16_candidates, load_luna25_table):
        with pytest.raises(FileNotFoundError):
            loader(tmp_path / "missing.csv")


def test_empty_tables_load(tmp_path):
    assert load_luna16_annotations(write(tmp_path, ANNOTATIONS.split("\n")[0] + "\n")).empty
    assert load_luna25_table(write(tmp_path, HEADER + "\n")).empty


def test_luna16_counts():
    ann = pd.DataFrame({"seriesuid": ["a", "a", "b"], "diameter_mm": [4.0, 5.0, 6.0]})
    cand = pd.DataFrame({"seriesuid": ["a", "b", "c", "c"], "class": [1, 0, 0, 0]})
    assert luna16_counts(ann, cand) == {
        "nodules": 3,
        "scans_with_nodules": 2,
        "candidates": 4,
        "candidate_scans": 3,
        "candidates_nodule": 1,
        "candidates_not_nodule": 3,
    }
    assert luna16_counts(None, None) == {}
    assert set(luna16_counts(ann, None)) == {"nodules", "scans_with_nodules"}


# --- LUNA25 ---------------------------------------------------------------------------


def test_luna25_table(tmp_path):
    path = write(tmp_path, LUNA25)
    before = path.read_bytes()
    df = load_luna25_table(path)
    assert list(df.columns) == list(LUNA25_COLS)
    assert df["PatientID"].tolist() == ["000101", "000101", "000101", "000202"]
    assert df["StudyDate"].tolist()[0] == "20000102"  # dates stay text
    assert df["NoduleID"].tolist()[0] == "000101_1"
    assert df["label"].tolist() == [0, 0, 1, 0] and df["label"].dtype == int
    assert df[["CoordX", "CoordY", "CoordZ"]].dtypes.eq(float).all()
    assert np.isnan(df.loc[3, "Age_at_StudyDate"])  # optional values may be missing
    assert path.read_bytes() == before


def test_luna25_keeps_extra_columns(tmp_path):
    text = "\n".join(f"{line},x" for line in LUNA25.strip("\n").split("\n"))
    text = text.replace("Gender,x", "Gender,Extra", 1)
    assert load_luna25_table(write(tmp_path, text))["Extra"].eq("x").all()


@pytest.mark.parametrize(
    ("text", "match"),
    [
        (drop_column(LUNA25, 9), "columns missing"),
        (drop_column(LUNA25, 0), "columns missing"),
        (replace_cell(LUNA25, 0, 0, ""), "without a PatientID"),
        (replace_cell(LUNA25, 1, 1, ""), "without a SeriesInstanceUID"),
        (replace_cell(LUNA25, 1, 8, ""), "without a NoduleID"),
        (replace_cell(LUNA25, 2, 3, ""), "CoordX"),
        (replace_cell(LUNA25, 2, 5, "n/a"), "CoordZ"),
        (replace_cell(LUNA25, 0, 9, "2"), "0 or 1"),
        (replace_cell(LUNA25, 0, 9, ""), "0 or 1"),
        (replace_cell(LUNA25, 0, 9, "malignant"), "0 or 1"),
    ],
)
def test_luna25_bad_tables_are_rejected(tmp_path, text, match):
    with pytest.raises((KeyError, ValueError), match=match):
        load_luna25_table(write(tmp_path, text))


def test_luna25_counts(tmp_path):
    df = load_luna25_table(write(tmp_path, LUNA25))
    copy = df.copy()
    assert luna25_counts(df) == {
        "rows": 4,
        "patients": 2,
        "scans": 3,
        "studies": 3,
        "nodules": 3,
        "rows_label_1": 1,
        "rows_label_0": 3,
        "patients_with_label_1": 1,
        "patients_only_label_0": 1,
        "series_in_several_patients": 0,
        "nodules_with_mixed_labels": 0,
    }
    pd.testing.assert_frame_equal(df, copy)


def test_luna25_counts_flag_integrity_problems(tmp_path):
    df = load_luna25_table(write(tmp_path, LUNA25))
    df.loc[3, "SeriesInstanceUID"] = "1.2.840.1.1"  # the same scan under two patients
    df.loc[1, "label"] = 1  # nodule 000101_1 labelled 0 in one row, 1 in another
    counts = luna25_counts(df)
    assert counts["series_in_several_patients"] == 1
    assert counts["nodules_with_mixed_labels"] == 1
