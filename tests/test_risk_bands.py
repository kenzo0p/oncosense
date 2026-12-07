"""serving.risk_bands: null until set with a source; arbitrary test cut-offs only."""

import math
from pathlib import Path

import pytest

from lungrisk.common.config import ConfigError, load_config
from lungrisk.serving.risk_bands import BANDS, NOT_SET, RiskBands, load_risk_bands

# Arbitrary cut-offs for tests; no medical meaning.
ROOT = Path(__file__).resolve().parents[1]
TEST = {"low_below": 0.2, "high_from": 0.6, "source": "TEST ONLY"}


def test_bands_split_the_probability_scale_at_the_cut_offs():
    bands, note = load_risk_bands({"risk_bands": TEST})
    assert note is None and bands == RiskBands(0.2, 0.6, "TEST ONLY")
    cases = [(0.0, "low"), (0, "low"), (0.19999, "low"), (0.2, "intermediate")]
    cases += [(0.5999, "intermediate"), (0.6, "high"), (1.0, "high"), (1, "high")]
    for p, band in cases:
        assert bands.band(p) == band, p
    assert {band for _, band in cases} == set(BANDS)


def test_equal_cut_offs_leave_no_intermediate_band():
    bands = RiskBands(0.3, 0.3, "TEST ONLY")
    assert bands.band(0.29) == "low" and bands.band(0.3) == "high"


@pytest.mark.parametrize("p", [-0.1, 1.1, math.nan, math.inf, None, "0.5", True])
def test_only_probabilities_get_a_band(p):
    with pytest.raises(ValueError, match="probability"):
        RiskBands(0.2, 0.6, "x").band(p)


@pytest.mark.parametrize(
    "serving",
    [{}, {"risk_bands": None}, {"risk_bands": {"low_below": None, "high_from": None}}],
)
def test_unset_bands_give_no_bands_and_the_reason(serving):
    assert load_risk_bands(serving) == (None, NOT_SET)


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ({"low_below": 0.2, "high_from": None, "source": "x"}, "both"),
        ({"low_below": None, "high_from": 0.6, "source": "x"}, "both"),
        ({"low_below": 0.2, "high_from": 0.6}, "cite"),
        ({"low_below": 0.2, "high_from": 0.6, "source": "  "}, "cite"),
        ({"low_below": 0.7, "high_from": 0.6, "source": "x"}, "not be above"),
        ({"low_below": 0, "high_from": 0.6, "source": "x"}, r"\(0, 1\)"),
        ({"low_below": 0.2, "high_from": 1, "source": "x"}, r"\(0, 1\)"),
        ({"low_below": "0.2", "high_from": 0.6, "source": "x"}, r"\(0, 1\)"),
        ({"low_below": True, "high_from": 0.6, "source": "x"}, r"\(0, 1\)"),
        ({"low_below": math.nan, "high_from": 0.6, "source": "x"}, r"\(0, 1\)"),
        ({**TEST, "medium_from": 0.4}, "Unknown"),
        ([0.2, 0.6], "mapping"),
    ],
)
def test_half_set_or_invalid_bands_are_refused(raw, match):
    with pytest.raises(ConfigError, match=match):
        load_risk_bands({"risk_bands": raw})


def test_the_input_is_not_modified():
    raw = {"risk_bands": dict(TEST, source="  TEST ONLY  ")}
    snapshot = {"risk_bands": dict(raw["risk_bands"])}
    bands, _ = load_risk_bands(raw)
    assert bands.source == "TEST ONLY" and raw == snapshot


def test_the_shipped_serving_config_sets_no_bands():
    """No invented thresholds: configs/serving.yaml leaves both cut-offs null."""
    cfg = load_config(ROOT / "configs" / "serving.yaml")
    assert load_risk_bands(cfg["serving"]) == (None, NOT_SET)


def test_the_demo_bands_say_they_are_placeholders():
    cfg = load_config(ROOT / "configs" / "serving_demo.yaml")
    bands, _ = load_risk_bands(cfg["serving"])
    assert "SYNTHETIC DEMO placeholder" in bands.source
    assert "no medical meaning" in bands.source
