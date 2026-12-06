"""Synthetic development cohort (lungrisk.clinical.synthetic). Outcomes come from the
arbitrary FAKE_PLCOM2012 stand-in (conftest), never the published coefficients."""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from conftest import FAKE_PLCOM2012, synthetic_marginals, write_fake_plcom2012
from scipy.stats import norm

from lungrisk.clinical.features import FIELDS, validate_schema
from lungrisk.clinical.plco import PLCOm2012, PLCOm2012NotSet
from lungrisk.clinical.synthetic import (
    NOTICE,
    generate_cohort,
    lognormal_from_bands,
    main,
    sample_field,
    write_cohort,
)

MODEL = PLCOm2012.from_config(FAKE_PLCOM2012)
SOURCE = Path(__file__).resolve().parents[1] / "src" / "lungrisk" / "clinical" / "synthetic.py"


def rng(seed=0):
    return np.random.default_rng(seed)


def test_header_says_pipeline_testing_only():
    head = SOURCE.read_text(encoding="utf-8").splitlines()[:8]
    assert any("SYNTHETIC DATA FOR PIPELINE TESTING ONLY" in line for line in head)
    assert "PIPELINE TESTING ONLY" in NOTICE


# --- sample_field ----------------------------------------------------------------------


def test_bands_are_whole_numbers_inside_the_bands_with_their_shares():
    spec = {"kind": "bands", "bands": [[0, 3, 1], [10, 12, 3]]}
    x = sample_field(spec, 20000, rng())
    assert set(np.unique(x)) == {0, 1, 2, 3, 10, 11, 12}
    assert (x >= 10).mean() == pytest.approx(0.75, abs=0.01)


def test_categories_map_to_schema_values():
    spec = {"kind": "categories", "counts": {"a": 1, "b": 3}, "to_schema": {"a": "x", "b": "y"}}
    x = sample_field(spec, 20000, rng())
    assert set(x) == {"x", "y"} and (x == "y").mean() == pytest.approx(0.75, abs=0.01)


def test_proportion():
    x = sample_field({"kind": "proportion", "count": 1, "of": 5}, 20000, rng())
    assert set(np.unique(x)) == {0, 1} and x.mean() == pytest.approx(0.2, abs=0.01)


@pytest.mark.parametrize("kind", ["lognormal_from_quartiles", "normal_from_quartiles"])
def test_quartile_families_match_quartiles_and_clip(kind):
    spec = {"kind": kind, "q1": 20.0, "median": 25.0, "q3": 35.0, "min": 10, "max": 60}
    x = sample_field(spec, 50000, rng())
    assert x.min() >= 10 and x.max() <= 60 and np.all(x == np.rint(x))
    assert np.median(x) == pytest.approx(25, abs=1)
    q1, q3 = np.percentile(x, [25, 75])
    if kind == "lognormal_from_quartiles":  # the ratio q3 / q1 is kept
        assert q3 / q1 == pytest.approx(35 / 20, rel=0.06)
    else:  # the interquartile range is kept
        assert q3 - q1 == pytest.approx(15, abs=1)


def test_lognormal_from_bands_recovers_a_known_distribution():
    mu, sigma = np.log(27.0), 0.2
    cuts = [18.5, 25, 30]
    cdf = norm.cdf((np.log(cuts) - mu) / sigma)
    counts = np.diff(np.concatenate([[0], cdf, [1]])) * 1e6
    fit = lognormal_from_bands(cuts, list(counts))
    assert fit == pytest.approx((mu, sigma), rel=1e-6)
    x = sample_field({"kind": "lognormal_from_bands", "cuts": cuts, "counts": counts}, 50000, rng())
    assert (x < 25).mean() == pytest.approx(cdf[1], abs=0.01)


@pytest.mark.parametrize(
    ("spec", "match"),
    [
        ({"kind": "spline"}, "Unknown"),
        ({"kind": "categories", "counts": {"a": 0}}, "positive total"),
        ({"kind": "categories", "counts": {"a": -1, "b": 2}}, "non-negative"),
        ({"kind": "proportion", "count": 6, "of": 5}, "count <= of"),
        (
            {"kind": "normal_from_quartiles", "q1": 5, "median": 4, "q3": 6, "min": 0, "max": 9},
            "q1 < median < q3",
        ),
        ({"kind": "lognormal_from_bands", "cuts": [1, 2], "counts": [1, 2]}, "len"),
        ({"kind": "lognormal_from_bands", "cuts": [10, 20], "counts": [0, 0, 1]}, "every cut"),
        ({"kind": "lognormal_from_bands", "cuts": [10, 20], "counts": [1, -1, 3]}, "negative"),
        ({"kind": "lognormal_from_bands", "cuts": [20, 10], "counts": [1, 2, 3]}, "increase"),
    ],
)
def test_bad_specs(spec, match):
    with pytest.raises(ValueError, match=match):
        sample_field(spec, 10, rng())


# --- generate_cohort -------------------------------------------------------------------


@pytest.fixture(scope="module")
def cohort():
    return generate_cohort(synthetic_marginals(), MODEL, n=20000, seed=3)


def test_columns_ids_and_codings(cohort):
    assert list(cohort.columns) == ["patient_id", "label", *FIELDS]
    assert cohort["patient_id"].is_unique
    assert cohort["patient_id"].iloc[0] == "SYN00001"
    assert set(cohort["label"]) == {0, 1}
    validate_schema(cohort, ranges=None)  # raises on any coding / logic problem


def test_logical_constraints(cohort):
    current = cohort["smoking_status"] == "current"
    assert set(cohort["smoking_status"]) == {"current", "former"}  # NLST: smokers only
    assert (cohort.loc[current, "years_since_quitting"] == 0).all()
    assert (cohort["smoking_duration"] + cohort["years_since_quitting"] <= cohort["age"]).all()


def test_marginals_match_the_config(cohort):
    fields = synthetic_marginals()["fields"]
    sex = fields["sex"]["counts"]
    assert (cohort["sex"] == "male").mean() == pytest.approx(
        sex["male"] / sum(sex.values()), abs=0.015
    )
    status = fields["smoking_status"]["counts"]
    assert (cohort["smoking_status"] == "current").mean() == pytest.approx(
        status["current"] / sum(status.values()), abs=0.015
    )
    copd = fields["copd"]
    assert cohort["copd"].mean() == pytest.approx(copd["count"] / copd["of"], abs=0.01)
    hisp = fields["hispanic"]
    assert (cohort["race_ethnicity"] == "hispanic").mean() == pytest.approx(
        hisp["count"] / hisp["of"], abs=0.005
    )
    q = fields["cigarettes_per_day"]
    assert cohort["cigarettes_per_day"].median() == pytest.approx(q["median"], abs=1)
    age = np.asarray(fields["age"]["bands"])
    assert (cohort["age"] <= 59).mean() == pytest.approx(age[0, 2] / age[:, 2].sum(), abs=0.015)


def test_outcomes_follow_the_model(cohort):
    p = MODEL.probability(cohort)
    assert cohort["label"].mean() == pytest.approx(p.mean(), abs=0.01)
    high = p > np.median(p)
    assert cohort.loc[high, "label"].mean() > cohort.loc[~high, "label"].mean()


def test_same_seed_same_cohort_different_seed_differs():
    m = synthetic_marginals()
    a = generate_cohort(m, MODEL, n=300, seed=1)
    pd.testing.assert_frame_equal(a, generate_cohort(m, MODEL, n=300, seed=1))
    assert not a.equals(generate_cohort(m, MODEL, n=300, seed=2))


def test_marginals_are_not_mutated():
    m = synthetic_marginals()
    before = copy.deepcopy(m)
    generate_cohort(m, MODEL, n=50, seed=1)
    assert m == before


def test_bad_n_and_categories_without_a_coefficient():
    m = synthetic_marginals()
    with pytest.raises(ValueError, match="positive"):
        generate_cohort(m, MODEL, n=0, seed=1)
    no_asian = copy.deepcopy(FAKE_PLCOM2012)
    del no_asian["terms"]["race_ethnicity"]["coefficients"]["asian"]
    with pytest.raises(ValueError, match="undefined"):
        generate_cohort(m, PLCOm2012.from_config(no_asian), n=2000, seed=1)


# --- write_cohort ----------------------------------------------------------------------


def config(tmp_path, *, n=200, source="synthetic", plco=None):
    marginals = tmp_path / "marginals.yaml"
    marginals.write_text(yaml.safe_dump(synthetic_marginals()), encoding="utf-8")
    return {
        "seed": 5,
        "run_name": "clinical_test",
        "paths": {"reports_dir": str(tmp_path / "reports")},
        "data": {"source": source, "clinical_path": str(tmp_path / "syn" / "cohort.csv")},
        "synthetic": {"n": n, "marginals": str(marginals)},
        "plcom2012": {"config": plco or write_fake_plcom2012(tmp_path / "plco.yaml")},
    }


def test_write_cohort_and_refuse_to_overwrite(tmp_path):
    cfg = config(tmp_path)
    path = write_cohort(cfg)
    df = pd.read_csv(path)
    assert len(df) == 200 and df["patient_id"].iloc[0] == "SYN00001"
    runs = list((tmp_path / "reports" / "runs").iterdir())
    assert len(runs) == 1 and runs[0].name.endswith("synthetic_cohort")
    assert NOTICE in (runs[0] / "metrics.json").read_text()
    assert "SYN00001" not in (runs[0] / "metrics.json").read_text()

    with pytest.raises(FileExistsError, match="--force"):
        write_cohort(cfg)
    write_cohort({**cfg, "synthetic": {**cfg["synthetic"], "n": 50}}, force=True)
    assert len(pd.read_csv(path)) == 50


def test_write_cohort_refuses_a_real_data_source(tmp_path):
    with pytest.raises(ValueError, match="not 'synthetic'"):
        write_cohort(config(tmp_path, source="table"))


def test_write_cohort_needs_the_coefficients(tmp_path):
    unset = copy.deepcopy(FAKE_PLCOM2012)
    unset["intercept"] = None
    plco = tmp_path / "unset.yaml"
    plco.write_text(yaml.safe_dump(unset), encoding="utf-8")
    with pytest.raises(PLCOm2012NotSet):
        write_cohort(config(tmp_path, plco=str(plco)))
    assert not (tmp_path / "syn").exists()


def test_cli(tmp_path, capsys):
    cfg = config(tmp_path, n=30)
    cfg_path = tmp_path / "clinical.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    main(["--config", str(cfg_path)])
    assert NOTICE in capsys.readouterr().out
    assert len(pd.read_csv(cfg["data"]["clinical_path"])) == 30
