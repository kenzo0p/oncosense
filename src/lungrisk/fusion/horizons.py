"""Fused risk by prediction horizon: ``{years: probability}``.

The planned NLST outcomes are lung cancer within 1, 3 and 6 years (``PLANNED_HORIZONS``);
one fusion pipeline is fitted per horizon, each on its own label. For now a run fits one
horizon: the window of ``data.label_col``, which ``fusion.horizon_years`` must state.
There is no default: the LUNA25 ``label`` (malignant nodule) comes with no documented
follow-up window, so setting it is the project owner's call (CLAUDE.md rule 4).

A run records ``horizons: {"<years>": "<model file>"}`` in ``artifacts.json``;
:meth:`FusionRiskModel.load` reads it back. Tests in ``tests/test_fusion_horizons.py``.
"""

from __future__ import annotations

import json
import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from lungrisk.fusion.stacking import prob_column

PLANNED_HORIZONS = (1, 3, 6)  # years


def check_horizon(value: Any) -> int:
    """``fusion.horizon_years`` as a positive whole number of years; raises if unset."""
    if value is None:
        raise ValueError(
            "Set fusion.horizon_years: the follow-up window in years that data.label_col "
            f"covers (planned NLST outcomes: {PLANNED_HORIZONS}). LUNA25 `label` (malignant "
            "nodule) has no documented window: check the dataset description first"
        )
    whole = (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool | np.bool_)
        and math.isfinite(value)
        and value == int(value)
    )
    if not whole:
        raise ValueError(f"fusion.horizon_years must be a whole number of years, got {value!r}")
    if int(value) < 1:
        raise ValueError("fusion.horizon_years must be >= 1")
    return int(value)


@dataclass
class FusionRiskModel:
    """One fitted fusion pipeline per horizon (years); input: one probability per stage."""

    pipelines: dict[int, Pipeline]
    stages: list[str]

    def __post_init__(self) -> None:
        if not self.pipelines:
            raise ValueError("A FusionRiskModel needs at least one horizon")
        self.pipelines = {check_horizon(h): p for h, p in self.pipelines.items()}
        if len(self.stages) < 2:
            raise ValueError("Fusion needs at least two input stages")

    @property
    def horizons(self) -> list[int]:
        return sorted(self.pipelines)

    @property
    def features(self) -> list[str]:
        return [prob_column(s) for s in self.stages]

    def predict_proba(self, X: pd.DataFrame) -> dict[int, np.ndarray]:
        """``{years: probabilities}`` for the rows of ``X`` (columns ``prob_<stage>``)."""
        missing = [c for c in self.features if c not in X.columns]
        if missing:
            raise KeyError(f"Columns missing: {missing}")
        return {h: self.pipelines[h].predict_proba(X[self.features])[:, 1] for h in self.horizons}

    def predict_one(self, probabilities: Mapping[str, float]) -> dict[int, float]:
        """``{years: probability}`` for one patient from ``{stage: probability}``."""
        if set(probabilities) != set(self.stages):
            raise ValueError(f"Give one probability for each of {self.stages}")
        X = pd.DataFrame([{prob_column(s): float(probabilities[s]) for s in self.stages}])
        return {h: float(p[0]) for h, p in self.predict_proba(X).items()}

    @classmethod
    def load(cls, run_dir: str | Path) -> FusionRiskModel:
        """From a fusion run folder (its ``artifacts.json``)."""
        artifacts = json.loads((Path(run_dir) / "artifacts.json").read_text(encoding="utf-8"))
        if "horizons" not in artifacts:
            raise ValueError(f"{run_dir} is a fusion run without horizons; retrain it")
        return cls(
            pipelines={int(h): joblib.load(path) for h, path in artifacts["horizons"].items()},
            stages=list(artifacts["inputs"]),
        )
