"""Aggregate summaries and figures of the data audit (synthetic values only)."""

import numpy as np
import pandas as pd
import pytest

from lungrisk.common import audit
from lungrisk.common.coordinates import ImageGeometry

IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
FLIPPED = (-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0)


def test_geometry_frame():
    geometries = {
        "a": ImageGeometry((0, 0, 0), (0.7, 0.7, 2.5), IDENTITY, size=(512, 512, 120)),
        "b": ImageGeometry((0, 0, 0), (0.6, 0.6, 1.0), FLIPPED, size=(512, 512, 300)),
        "c": ImageGeometry((0, 0, 0), (0.8, 0.8, 5.0), IDENTITY),  # no size known
    }
    df = audit.geometry_frame(geometries).set_index("scan")
    assert df.loc["a", "spacing_z"] == 2.5 and df.loc["b", "size_z"] == 300
    assert df.loc["a", "extent_z_mm"] == pytest.approx(300.0)
    assert df["identity_direction"].tolist() == [True, False, True]
    assert np.isnan(df.loc["c", "size_z"]) and np.isnan(df.loc["c", "extent_z_mm"])
    assert list(audit.geometry_frame({}).columns) == [
        "scan",
        *audit.GEOMETRY_COLS,
        "extent_z_mm",
        "identity_direction",
    ]


def test_describe():
    values = np.array([1.0, 2.0, 3.0, 4.0, np.nan])
    out = audit.describe(values)
    assert out["n"] == 4 and out["n_missing"] == 1
    assert out["mean"] == 2.5 and out["50%"] == 2.5 and out["max"] == 4.0
    assert all(isinstance(v, int | float) for v in out.values())  # JSON-ready
    assert np.isnan(values[-1])  # input untouched
    assert audit.describe([]) == {"n": 0, "n_missing": 0}
    assert audit.describe([np.nan]) == {"n": 0, "n_missing": 1}
    single = audit.describe([7.0])
    assert single["std"] is None and single["min"] == 7.0  # one value: no std


def test_class_balance_counts_missing_values():
    labels = pd.Series([1, 0, 0, None, 0])
    copy = labels.copy()
    out = audit.class_balance(labels, name="label")
    assert list(out.columns) == ["label", "count", "fraction"]
    assert dict(zip(out["label"].astype(str), out["count"], strict=True)) == {
        "0.0": 3,
        "1.0": 1,
        "missing": 1,
    }
    assert out["fraction"].sum() == pytest.approx(1.0)
    pd.testing.assert_series_equal(labels, copy)
    assert audit.class_balance(pd.Series([], dtype=float)).empty


def test_class_balance_of_text_categories():
    out = audit.class_balance(pd.Series(["nodule", "not nodule", "not nodule"]))
    assert out.set_index("class")["count"].to_dict() == {"nodule": 1, "not nodule": 2}


def test_missing_values():
    df = pd.DataFrame({"a": [1, None, None], "b": [1, 2, 3], "c": ["x", None, "z"]})
    out = audit.missing_values(df)
    assert out["column"].tolist() == ["a", "c", "b"]  # most missing first
    assert out["n_missing"].tolist() == [2, 1, 0]
    assert out["pct_missing"].tolist()[0] == pytest.approx(200 / 3)
    empty = audit.missing_values(pd.DataFrame({"a": []}))
    assert empty["n_missing"].tolist() == [0] and empty["pct_missing"].tolist() == [0.0]


def test_plots_write_png_files(tmp_path):
    paths = [
        audit.plot_histogram(
            [1.0, 2.0, np.nan, 2.5], tmp_path / "sub" / "h.png", title="t", xlabel="mm"
        ),
        audit.plot_histograms(
            {"x": [0.7, 0.8], "y": [np.nan], "z": [1.0, 2.5]},
            tmp_path / "hs.png",
            title="t",
            xlabel="mm",
        ),
        audit.plot_counts(pd.Series({0: 10, 1: 3}), tmp_path / "c.png", title="t", xlabel="x"),
        audit.plot_counts({"a": 1}, tmp_path / "d.png", title="t", xlabel="x"),
    ]
    for path in paths:
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_plots_refuse_empty_input(tmp_path):
    with pytest.raises(ValueError, match="No values"):
        audit.plot_histogram([np.nan, np.inf], tmp_path / "h.png", title="t", xlabel="mm")
    with pytest.raises(ValueError, match="No values"):
        audit.plot_histograms({"x": []}, tmp_path / "hs.png", title="t", xlabel="mm")
    with pytest.raises(ValueError, match="No values"):
        audit.plot_histograms({}, tmp_path / "hs.png", title="t", xlabel="mm")
    with pytest.raises(ValueError, match="No counts"):
        audit.plot_counts({}, tmp_path / "c.png", title="t", xlabel="x")
    assert not list(tmp_path.iterdir())


def test_plot_input_is_not_modified(tmp_path):
    values = np.array([1.0, np.nan, 3.0])
    audit.plot_histogram(values, tmp_path / "h.png", title="t", xlabel="mm")
    np.testing.assert_array_equal(values, [1.0, np.nan, 3.0])
