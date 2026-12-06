"""PLCOm2012 implementation (lungrisk.clinical.plco).

The arithmetic tests use ARBITRARY coefficients chosen to make the expected values easy
to compute by hand. They are NOT the published PLCOm2012 coefficients and carry no
medical meaning. The published values live only in configs/plcom2012.yaml, pasted from
the paper; test_worked_example_from_the_paper checks them once they are there.
"""

import contextlib
import copy
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from conftest import FAKE_PLCOM2012

from lungrisk.clinical.plco import PLCOm2012, PLCOm2012NotSet

REPO_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "plcom2012.yaml"

FAKE = FAKE_PLCOM2012  # arbitrary test values (see module docstring)

PERSON = {
    "age": 62,
    "race_ethnicity": "black",
    "education": 2,
    "bmi": 30.0,
    "copd": 1,
    "personal_cancer_history": 0,
    "family_history_lung_cancer": 1,
    "smoking_status": "former",
    "cigarettes_per_day": 20,
    "smoking_duration": 45,
    "years_since_quitting": 6,
}
# By hand: -2 + 0.1*2 + 0.5 - 0.2*(-2) - 0.1*5 + 0.3 + 0 + 0.6 + 0 - 1*(0.5 - 0.5)
#          + 0.02*5 - 0.05*(-4) = -0.2
PERSON_LOGIT = -0.2


def test_hand_computed_example():
    model = PLCOm2012.from_config(FAKE)
    df = pd.DataFrame([PERSON])
    copy_df = df.copy()
    assert model.linear_predictor(df)[0] == pytest.approx(PERSON_LOGIT)
    assert model.probability(df)[0] == pytest.approx(1 / (1 + math.exp(-PERSON_LOGIT)))
    pd.testing.assert_frame_equal(df, copy_df)  # not mutated


def test_each_term_form():
    model = PLCOm2012.from_config(FAKE)
    base = pd.DataFrame([PERSON])
    lp0 = model.linear_predictor(base)[0]
    changes = {
        "age": (63, 0.1),  # centred: + coefficient per unit
        "copd": (0, -0.3),  # indicator
        "race_ethnicity": ("white", -0.5),  # category
        "smoking_status": ("current", 0.7),
        "cigarettes_per_day": (40, -1.0 * ((40 / 10) ** -1 - (20 / 10) ** -1)),  # power
    }
    for field, (value, delta) in changes.items():
        lp = model.linear_predictor(base.assign(**{field: value}))[0]
        assert lp - lp0 == pytest.approx(delta), field


def test_not_applicable_rows_are_nan():
    model = PLCOm2012.from_config(FAKE)
    df = pd.DataFrame(
        [
            PERSON,
            {**PERSON, "smoking_status": "never"},  # developed in smokers only
            {**PERSON, "bmi": np.nan},  # missing input
            {**PERSON, "race_ethnicity": "other"},  # no coefficient for the group
            {**PERSON, "cigarettes_per_day": 0},  # (0 / 10) ** -1 is undefined
        ]
    )
    p = model.probability(df)
    assert np.isfinite(p[0]) and np.isnan(p[1:]).all()


def test_missing_column_raises():
    model = PLCOm2012.from_config(FAKE)
    with pytest.raises(KeyError, match="bmi"):
        model.probability(pd.DataFrame([PERSON]).drop(columns="bmi"))


def test_null_values_are_refused_with_their_names():
    cfg = copy.deepcopy(FAKE)
    cfg["intercept"] = None
    cfg["terms"]["age"]["centre"] = None
    with pytest.raises(
        PLCOm2012NotSet, match=r"2 value\(s\) not set.*intercept.*terms\.age\.centre"
    ):
        PLCOm2012.from_config(cfg)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda c: c["terms"].update(height={"form": "indicator", "coefficient": 1}), "schema"),
        (lambda c: c["terms"]["age"].update(form="spline"), "form must be"),
        (lambda c: c["terms"]["age"].update(scale=2), "unexpected keys"),
        (lambda c: c["terms"]["race_ethnicity"]["coefficients"].update(martian=1), "levels"),
        (lambda c: c["terms"].update(copd={"form": "category", "coefficients": {"1": 0}}), "not a"),
        (lambda c: c["terms"]["cigarettes_per_day"].update(scale=0), "positive"),
        (lambda c: c["terms"]["copd"].update(coefficient="0.3"), "finite number"),
        (lambda c: c["terms"]["copd"].update(coefficient=True), "finite number"),
        (lambda c: c.update(intercept=float("nan")), "finite number"),
        (lambda c: c.update(terms={}), "no terms"),
    ],
)
def test_bad_configs_are_rejected(change, match):
    cfg = copy.deepcopy(FAKE)
    change(cfg)
    with pytest.raises(ValueError, match=match):
        PLCOm2012.from_config(cfg)


def test_load_reads_yaml_and_ignores_the_worked_example(tmp_path):
    path = tmp_path / "m.yaml"
    path.write_text(
        yaml.safe_dump({**FAKE, "worked_example": {"probability": None}}, sort_keys=False)
    )
    assert PLCOm2012.load(path).inputs == list(FAKE["terms"])
    with pytest.raises(FileNotFoundError):
        PLCOm2012.load(tmp_path / "missing.yaml")


def test_repository_config_covers_every_predictor():
    """The template lists all terms; until the paper's values are pasted it is refused."""
    cfg = yaml.safe_load(REPO_CONFIG.read_text(encoding="utf-8"))
    assert set(cfg["terms"]) == set(FAKE["terms"])
    assert set(cfg["worked_example"]["inputs"]) == set(FAKE["terms"])
    with contextlib.suppress(PLCOm2012NotSet):  # refused until the values are pasted
        PLCOm2012.from_config(cfg)


def test_worked_example_from_the_paper():
    cfg = yaml.safe_load(REPO_CONFIG.read_text(encoding="utf-8"))
    example = cfg["worked_example"]
    unset = [k for k, v in example["inputs"].items() if v is None]
    if unset or example["probability"] is None or example["tolerance"] is None:
        pytest.skip("Paste the worked example into configs/plcom2012.yaml (worked_example)")
    try:
        model = PLCOm2012.from_config(cfg)
    except PLCOm2012NotSet as exc:
        pytest.skip(f"Paste the PLCOm2012 coefficients first: {exc}")
    p = model.probability(pd.DataFrame([example["inputs"]]))[0]
    assert p == pytest.approx(example["probability"], abs=example["tolerance"]), example["source"]
