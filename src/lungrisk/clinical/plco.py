"""PLCOm2012: 6-year lung cancer probability for ever-smokers.

Source: Tammemägi MC, Katki HA, Hocking WG, Church TR, Caporaso N, Kvale PA, Chaturvedi
AK, Silvestri GA, Riley TL, Commins J, Berg CD. Selection criteria for lung-cancer
screening. N Engl J Med. 2013;368(8):728-736. doi:10.1056/NEJMoa1211776 (PMID 23425165).

No coefficient or centring constant is written in code (CLAUDE.md): they are read from
``configs/plcom2012.yaml``, pasted from the paper. :meth:`PLCOm2012.from_config` refuses
any null value and lists what is missing.

    logit = intercept + sum(terms);  probability = 1 / (1 + exp(-logit))

Term forms, for the schema field ``x`` of the same name (``lungrisk.clinical.features``):

* ``centred``:   ``coefficient * (x - centre)``
* ``indicator``: ``coefficient * x`` (``x`` is 0/1)
* ``power``:     ``coefficient * ((x / scale) ** exponent - centre)``
* ``category``:  ``coefficients[x]`` (the reference group has 0)

The probability is NaN for never smokers (the model was developed in smokers), for a
missing input, and for a category without a coefficient (e.g. ``race_ethnicity`` =
``other``). Tests in ``tests/test_clinical_plco.py``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from lungrisk.clinical.features import EVER_SMOKER, FIELDS

# The paper's outcome: lung cancer diagnosed within 6 years (Tammemägi et al., N Engl J
# Med 2013; doi:10.1056/NEJMoa1211776, see the module docstring).
HORIZON_YEARS = 6
SOURCE = (
    "Tammemägi MC, et al. Selection criteria for lung-cancer screening. N Engl J Med. "
    "2013;368(8):728-736. doi:10.1056/NEJMoa1211776"
)

FORMS: dict[str, tuple[str, ...]] = {
    "centred": ("coefficient", "centre"),
    "indicator": ("coefficient",),
    "power": ("coefficient", "scale", "exponent", "centre"),
    "category": ("coefficients",),
}


class PLCOm2012NotSet(ValueError):
    """``configs/plcom2012.yaml`` still has values to paste from the paper."""


def _nulls(value: Any, path: str) -> list[str]:
    if value is None:
        return [path]
    if isinstance(value, Mapping):
        return [n for k, v in value.items() for n in _nulls(v, f"{path}.{k}" if path else k)]
    return []


def _number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not np.isfinite(value):
        raise ValueError(f"PLCOm2012 {path} must be a finite number, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class PLCOm2012:
    intercept: float
    terms: Mapping[str, Mapping[str, Any]]

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], *, source: str = "plcom2012 config") -> PLCOm2012:
        """Validate the model section of ``configs/plcom2012.yaml`` (``worked_example`` is
        ignored). Raises :class:`PLCOm2012NotSet` while any value is null."""
        model = {k: v for k, v in cfg.items() if k != "worked_example"}
        missing = _nulls(model, "")
        if missing:
            raise PLCOm2012NotSet(
                f"{source}: {len(missing)} value(s) not set yet ({', '.join(missing[:6])}"
                f"{', ...' if len(missing) > 6 else ''}). Paste them from Tammemägi et al., "
                "N Engl J Med 2013 (doi:10.1056/NEJMoa1211776)."
            )
        terms = model.get("terms") or {}
        if not terms:
            raise ValueError(f"{source}: no terms")
        checked: dict[str, dict[str, Any]] = {}
        for name, term in terms.items():
            field = FIELDS.get(name)
            if field is None:
                raise ValueError(f"{source}: term {name!r} is not a schema field")
            form = term.get("form")
            if form not in FORMS:
                raise ValueError(f"{source}: terms.{name}.form must be one of {list(FORMS)}")
            extra = set(term) - {"form", *FORMS[form]}
            if extra:
                raise ValueError(f"{source}: terms.{name} has unexpected keys {sorted(extra)}")
            if form == "category":
                if field.kind != "category":
                    raise ValueError(f"{source}: terms.{name} is not a category field")
                coefs = term.get("coefficients") or {}
                bad = sorted(set(coefs) - set(field.levels))
                if bad or not coefs:
                    raise ValueError(
                        f"{source}: terms.{name}.coefficients keys must be levels of "
                        f"{name} {list(field.levels)}; unknown: {bad}"
                    )
                checked[name] = {
                    "form": form,
                    "coefficients": {
                        k: _number(v, f"terms.{name}.coefficients.{k}") for k, v in coefs.items()
                    },
                }
            else:
                checked[name] = {"form": form} | {
                    key: _number(term.get(key), f"terms.{name}.{key}") for key in FORMS[form]
                }
                if form == "power" and checked[name]["scale"] <= 0:
                    raise ValueError(f"{source}: terms.{name}.scale must be positive")
        return cls(intercept=_number(model.get("intercept"), "intercept"), terms=checked)

    @classmethod
    def load(cls, path: str | Path) -> PLCOm2012:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"PLCOm2012 config not found: {path}")
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return cls.from_config(cfg, source=str(path))

    @property
    def inputs(self) -> list[str]:
        return list(self.terms)

    def linear_predictor(self, df: pd.DataFrame) -> np.ndarray:
        """Log-odds per row; NaN where the model does not apply (see module docstring).

        ``df`` holds schema fields in schema coding (``validate_schema``); not modified.
        """
        missing = [c for c in [*self.inputs, "smoking_status"] if c not in df.columns]
        if missing:
            raise KeyError(f"PLCOm2012 needs column(s) {missing}")
        logit = np.full(len(df), self.intercept)
        for name, term in self.terms.items():
            x = df[name]
            form = term["form"]
            if form == "category":
                contrib = x.map(term["coefficients"]).to_numpy(dtype=float)  # unknown -> NaN
            else:
                v = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
                if form == "centred":
                    contrib = term["coefficient"] * (v - term["centre"])
                elif form == "indicator":
                    contrib = term["coefficient"] * v
                else:  # power
                    with np.errstate(divide="ignore", invalid="ignore"):
                        powered = (v / term["scale"]) ** term["exponent"]
                    powered[~np.isfinite(powered)] = np.nan
                    contrib = term["coefficient"] * (powered - term["centre"])
            logit = logit + contrib
        ever = df["smoking_status"].isin(EVER_SMOKER).to_numpy()
        return np.where(ever, logit, np.nan)

    def probability(self, df: pd.DataFrame) -> np.ndarray:
        """6-year lung cancer probability per row (NaN where the model does not apply)."""
        lp = self.linear_predictor(df)
        with np.errstate(over="ignore"):
            return 1.0 / (1.0 + np.exp(-lp))
