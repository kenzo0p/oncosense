# =========================================================================================
# SYNTHETIC DATA FOR PIPELINE TESTING ONLY.
# The people generated here do not exist. Their values are drawn independently from
# published cohort marginals and their outcomes from the PLCOm2012 model, so any result
# obtained on them only shows that the pipeline runs; it says nothing about real patients
# and must never be reported as a clinical or scientific finding.
# =========================================================================================
"""Synthetic Stage 1 development cohort (default 20 000 people), for pipeline testing.

    python -m lungrisk.clinical.synthetic --config configs/clinical.yaml
    # or: make synthetic-clinical

* Marginals: ``configs/synthetic_cohort.yaml`` (counts from the NLST baseline paper, each
  cited there). Fields are drawn independently, except for logical constraints: never
  smokers are not generated (NLST enrolled smokers only); current smokers have
  ``years_since_quitting`` 0; ``smoking_duration + years_since_quitting <= age``.
* Distribution families: ``bands`` (whole numbers uniform within a band),
  ``categories``, ``proportion`` (0/1), ``normal_from_quartiles`` (median and
  interquartile range matched), ``lognormal_from_quartiles`` (median and the ratio
  q3 / q1 matched; a skewed published distribution keeps its median and spread but not
  both quartiles exactly), both rounded and clipped to the published min / max,
  ``lognormal_from_bands`` (log-normal fitted to the share of people below each
  published cut point).
* Outcome: ``label`` ~ Bernoulli(PLCOm2012 6-year probability), so generation needs the
  coefficients in ``configs/plcom2012.yaml``.
* Output: ``data.clinical_path`` (gitignored), schema field names, IDs ``SYN00001``...
  An existing file is never overwritten without ``--force`` (its test patients may have
  been evaluated already).

Tests in ``tests/test_clinical_synthetic.py``.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm

from lungrisk.clinical.features import FIELDS, validate_schema
from lungrisk.clinical.plco import PLCOm2012
from lungrisk.common.config import load_config
from lungrisk.common.log import get_logger
from lungrisk.common.tracking import start_run

logger = get_logger(__name__)

NOTICE = "SYNTHETIC DATA FOR PIPELINE TESTING ONLY: these people do not exist."
Z_Q3 = float(norm.ppf(0.75))  # standard-normal upper quartile (IQR of N(0,1) = 2 * Z_Q3)


def _probabilities(counts: Mapping[Any, float]) -> tuple[list[Any], np.ndarray]:
    keys = list(counts)
    p = np.asarray([counts[k] for k in keys], dtype=float)
    if (p < 0).any() or p.sum() <= 0:
        raise ValueError(f"Counts must be non-negative with a positive total: {dict(counts)}")
    return keys, p / p.sum()


def lognormal_from_bands(cuts: list[float], counts: list[float]) -> tuple[float, float]:
    """(mu, sigma) of a log-normal whose CDF at each cut matches the published shares.

    ``counts`` has one more entry than ``cuts`` (people below the first cut, between cuts,
    above the last). Least squares of ``log(cut) = mu + sigma * z(share below cut)``.
    """
    if len(counts) != len(cuts) + 1 or len(cuts) < 2:
        raise ValueError("lognormal_from_bands needs >= 2 cuts and len(cuts) + 1 counts")
    counts_arr = np.asarray(counts, dtype=float)
    if (counts_arr < 0).any() or counts_arr.sum() <= 0:
        raise ValueError("lognormal_from_bands counts must be non-negative with a positive total")
    share = np.cumsum(counts_arr)[:-1] / counts_arr.sum()
    if not ((share > 0) & (share < 1)).all():
        raise ValueError("lognormal_from_bands needs people below and above every cut point")
    z = norm.ppf(share)
    sigma, mu = np.polyfit(z, np.log(np.asarray(cuts, dtype=float)), 1)
    if not sigma > 0:
        raise ValueError("Band counts do not increase with the cut points")
    return float(mu), float(sigma)


def sample_field(spec: Mapping[str, Any], n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw ``n`` values from one marginal of ``configs/synthetic_cohort.yaml``."""
    kind = spec["kind"]
    if kind == "bands":
        bands = np.asarray(spec["bands"], dtype=float)
        _, p = _probabilities({i: c for i, c in enumerate(bands[:, 2])})
        which = rng.choice(len(bands), size=n, p=p)
        low, high = bands[which, 0].astype(int), bands[which, 1].astype(int)
        return rng.integers(low, high + 1).astype(float)  # whole numbers, both ends included
    if kind == "categories":
        keys, p = _probabilities(spec["counts"])
        values = np.asarray(keys, dtype=object)[rng.choice(len(keys), size=n, p=p)]
        to_schema = spec.get("to_schema")
        if to_schema:
            values = np.asarray([to_schema[v] for v in values], dtype=object)
        return values
    if kind == "proportion":
        if not 0 <= spec["count"] <= spec["of"] or spec["of"] <= 0:
            raise ValueError(f"proportion needs 0 <= count <= of: {dict(spec)}")
        return (rng.random(n) < spec["count"] / spec["of"]).astype(float)
    if kind in ("lognormal_from_quartiles", "normal_from_quartiles"):
        q1, median, q3 = (float(spec[k]) for k in ("q1", "median", "q3"))
        if not q1 < median < q3:
            raise ValueError(f"{kind} needs q1 < median < q3: {dict(spec)}")
        if kind == "lognormal_from_quartiles":
            sigma = (np.log(q3) - np.log(q1)) / (2 * Z_Q3)
            values = np.exp(rng.normal(np.log(median), sigma, size=n))
        else:
            values = rng.normal(median, (q3 - q1) / (2 * Z_Q3), size=n)
        return np.clip(np.rint(values), spec["min"], spec["max"])
    if kind == "lognormal_from_bands":
        mu, sigma = lognormal_from_bands(spec["cuts"], spec["counts"])
        return np.round(np.exp(rng.normal(mu, sigma, size=n)), 1)
    raise ValueError(f"Unknown marginal kind {kind!r}")


def generate_cohort(
    marginals: Mapping[str, Any],
    model: PLCOm2012,
    *,
    n: int,
    seed: int,
    id_prefix: str = "SYN",
) -> pd.DataFrame:
    """``n`` synthetic people with schema fields and a PLCOm2012-drawn ``label``.

    Columns: ``patient_id``, ``label`` and the schema fields. Deterministic for a seed.
    """
    if n < 1:
        raise ValueError("n must be positive")
    fields = marginals["fields"]
    rng = np.random.default_rng(seed)
    draw = {name: sample_field(spec, n, rng) for name, spec in fields.items()}

    race = draw.pop("race")
    hispanic = draw.pop("hispanic").astype(bool)
    draw["race_ethnicity"] = np.where(hispanic, "hispanic", race).astype(object)
    df = pd.DataFrame(draw)
    current = df["smoking_status"] == "current"
    df.loc[current, "years_since_quitting"] = 0.0
    # Smoking started at age >= 0 (published duration range is kept by clip in sampling).
    df["smoking_duration"] = np.minimum(
        df["smoking_duration"], df["age"] - df["years_since_quitting"]
    )

    order = [f for f in FIELDS if f in df.columns]
    df = df[order + [c for c in df.columns if c not in order]]  # schema order
    df, _ = validate_schema(df, ranges=None)  # codings and logic (ranges: at training)
    prob = model.probability(df)
    if np.isnan(prob).any():
        raise ValueError(
            f"PLCOm2012 is undefined for {int(np.isnan(prob).sum())} synthetic people; "
            "check that every generated category has a coefficient"
        )
    width = max(5, len(str(n)))
    df.insert(0, "label", (rng.random(n) < prob).astype(int))
    df.insert(0, "patient_id", [f"{id_prefix}{i:0{width}d}" for i in range(1, n + 1)])
    return df


def write_cohort(cfg: Mapping[str, Any], *, force: bool = False) -> Path:
    """Generate the cohort of a Stage 1 config and write it to ``data.clinical_path``."""
    data_cfg, syn = cfg["data"], cfg.get("synthetic") or {}
    if data_cfg.get("source") != "synthetic":
        raise ValueError("data.source is not 'synthetic'; refusing to write synthetic data")
    path = Path(data_cfg["clinical_path"])
    if path.exists() and not force:
        raise FileExistsError(
            f"{path} exists. Its test patients may already be evaluated; pass --force only "
            "if no model has been evaluated on it (CLAUDE.md rule 1)."
        )
    model = PLCOm2012.load(cfg["plcom2012"]["config"])  # raises until coefficients are set
    marginals_path = Path(syn["marginals"])
    marginals = yaml.safe_load(marginals_path.read_text(encoding="utf-8"))
    with start_run({**cfg, "run_name": "synthetic_cohort"}) as run:
        df = generate_cohort(marginals, model, n=int(syn.get("n", 20000)), seed=cfg["seed"])
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        run.save_metrics(
            {
                "synthetic_cohort": {
                    "notice": NOTICE,
                    "path": str(path),
                    "n": len(df),
                    "n_positive": int(df["label"].sum()),
                    "prevalence": float(df["label"].mean()),
                }
            }
        )
        logger.warning("%s Wrote %d rows to %s", NOTICE, len(df), path)
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=f"Write the synthetic Stage 1 cohort. {NOTICE}")
    parser.add_argument("--config", default="configs/clinical.yaml", help="Stage 1 config")
    parser.add_argument("--force", action="store_true", help="overwrite an existing file")
    args = parser.parse_args(argv)
    path = write_cohort(load_config(args.config), force=args.force)
    print(f"{NOTICE}\nWrote {path}")


if __name__ == "__main__":
    main()
