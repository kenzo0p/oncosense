"""Stage 1 clinical feature transforms.

Pure, vectorised functions; each one has tests in ``tests/test_clinical_transforms.py``.
Any medical constant below carries a citation (CLAUDE.md rule).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# One pack-year = an average of 20 cigarettes (1 pack) per day for 1 year.
# Source: US Preventive Services Task Force. Screening for Lung Cancer: US Preventive
# Services Task Force Recommendation Statement. JAMA. 2021;325(10):962-970.
# doi:10.1001/jama.2021.1117 (PMID 33687470)
CIGARETTES_PER_PACK = 20


def pack_years(
    cigarettes_per_day: pd.Series | np.ndarray | float,
    years_smoked: pd.Series | np.ndarray | float,
) -> pd.Series | np.ndarray | float:
    """Cumulative smoking exposure in pack-years: (cigarettes/day / 20) x years smoked.

    Missing values propagate as NaN. Negative inputs raise ``ValueError``.
    Returns the same container type as the inputs (Series in, Series out).
    """
    cpd = np.asarray(cigarettes_per_day, dtype=float)
    years = np.asarray(years_smoked, dtype=float)
    if np.any(cpd < 0) or np.any(years < 0):  # NaN compares False, so NaN passes through
        raise ValueError("cigarettes_per_day and years_smoked must be non-negative")

    result = (cpd / CIGARETTES_PER_PACK) * years
    if isinstance(cigarettes_per_day, pd.Series):
        return pd.Series(result, index=cigarettes_per_day.index, name="pack_years")
    if np.ndim(result) == 0:
        return float(result)
    return result
