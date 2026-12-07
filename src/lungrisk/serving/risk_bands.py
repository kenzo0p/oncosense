"""Risk bands (low / intermediate / high) of the API's assessments (``serving.risk_bands``).

The two cut-offs are medical thresholds, so CLAUDE.md forbids inventing them: they stay
null in ``configs/serving.yaml`` until they are set together with ``source``, a citation
(authors, title, journal, year, DOI/PMID) for cut-offs that fit the served model's
outcome and horizon. Until then :func:`load_risk_bands` returns no bands with the reason,
and the API answers ``risk_band: null`` with that note (as it does for PLCOm2012 without
its coefficients). Setting only one cut-off, or cut-offs without a source, is refused.

Only standard-library imports. Tests in ``tests/test_risk_bands.py``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from lungrisk.common.config import ConfigError

BANDS = ("low", "intermediate", "high")
SETTINGS = ("low_below", "high_from", "source")
NOT_SET = (
    "Risk bands are not set: serving.risk_bands.low_below and high_from stay null until "
    "cut-offs with a cited source are added"
)


@dataclass(frozen=True)
class RiskBands:
    """``low`` below ``low_below``, ``high`` from ``high_from`` on, else ``intermediate``."""

    low_below: float
    high_from: float
    source: str

    def __post_init__(self) -> None:
        for name in ("low_below", "high_from"):
            value = getattr(self, name)
            if not _is_number(value) or not 0 < value < 1:
                raise ValueError(f"serving.risk_bands.{name} must be a probability in (0, 1)")
        if self.low_below > self.high_from:
            raise ValueError("serving.risk_bands.low_below must not be above high_from")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("serving.risk_bands.source: cite where the cut-offs come from")

    def band(self, probability: float) -> str:
        """The band of one predicted probability."""
        if not _is_number(probability) or not 0 <= probability <= 1:
            raise ValueError("A risk band needs a probability in [0, 1]")
        if probability < self.low_below:
            return "low"
        if probability >= self.high_from:
            return "high"
        return "intermediate"

    def to_dict(self) -> dict[str, Any]:
        return {"low_below": self.low_below, "high_from": self.high_from, "source": self.source}


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def load_risk_bands(serving: Mapping[str, Any]) -> tuple[RiskBands | None, str | None]:
    """``serving.risk_bands`` -> ``(bands, None)``, or ``(None, reason)`` while both
    cut-offs are null. Raises :class:`ConfigError` for a half-set or invalid section."""
    raw = serving.get("risk_bands")
    if raw is None:
        return None, NOT_SET
    if not isinstance(raw, Mapping):
        raise ConfigError("serving.risk_bands must be a mapping (see configs/serving.yaml)")
    unknown = sorted(set(raw) - set(SETTINGS))
    if unknown:
        raise ConfigError(f"Unknown serving.risk_bands setting(s) {unknown}; known: {SETTINGS}")
    low, high, source = (raw.get(k) for k in SETTINGS)
    if low is None and high is None:
        return None, NOT_SET
    if low is None or high is None:
        raise ConfigError("Set both serving.risk_bands.low_below and high_from, or neither")
    try:
        return RiskBands(low, high, source.strip() if isinstance(source, str) else source), None
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
