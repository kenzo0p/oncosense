"""Join per-patient clinical features with per-patient CT features/scores.

Tests in ``tests/test_fusion.py``.
"""

from __future__ import annotations

import pandas as pd

from lungrisk.common.log import get_logger

logger = get_logger(__name__)


def merge_modalities(
    clinical: pd.DataFrame,
    imaging: pd.DataFrame,
    *,
    patient_col: str,
    how: str = "inner",
) -> pd.DataFrame:
    """One-to-one join of clinical and imaging tables on ``patient_col``.

    Raises ``ValueError`` if either table has duplicate patients or if the two tables
    share a non-key column (which pandas would otherwise silently suffix ``_x``/``_y``).
    """
    if how not in {"inner", "left"}:
        raise ValueError("how must be 'inner' or 'left'")
    for name, frame in (("clinical", clinical), ("imaging", imaging)):
        if patient_col not in frame.columns:
            raise KeyError(f"'{patient_col}' missing from {name} table")
        dupes = frame[patient_col][frame[patient_col].duplicated()].unique()
        if len(dupes):
            raise ValueError(f"{name} table has duplicate patients, e.g. {list(dupes[:5])}")

    shared = (set(clinical.columns) & set(imaging.columns)) - {patient_col}
    if shared:
        raise ValueError(f"Column name clash between modalities: {sorted(shared)}")

    merged = clinical.merge(imaging, on=patient_col, how=how, validate="one_to_one")
    dropped = len(set(clinical[patient_col]) - set(merged[patient_col]))
    if dropped:
        logger.warning("%d clinical patient(s) have no imaging and were dropped", dropped)
    return merged
