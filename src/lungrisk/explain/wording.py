"""The words Stage 4 uses in every output (figures, JSON, console).

Explanations describe what the model's prediction is associated with. Every label says
"associated with higher (or lower) predicted risk"; no output claims that a feature or
image region brings about the disease. Shared by the tabular (SHAP) and CT (Grad-CAM)
processes, so no heavy imports here. Tests in ``tests/test_explain_wording.py``.
"""

from __future__ import annotations

import re

HIGHER = "associated with higher predicted risk"
LOWER = "associated with lower predicted risk"

SHAP_INTERPRETATION = (
    f"Positive SHAP values are {HIGHER}, negative values {LOWER} (log-odds, relative to "
    "the average over the reference patients). They describe the model, not biology."
)
GRAD_CAM_INTERPRETATION = (
    f"Bright regions are {HIGHER}: their features raised the model's malignancy logit. "
    "They show where the model looked, not a lesion outline or a diagnosis."
)
DISCLAIMER = "Research prototype, not for clinical use."

# Words no output may contain: an explanation shows an association with the model's
# predicted risk, never a cause. Matches "cause", "causes", "causal", "causing", ...
# (case-insensitive, whole words, so "because" is fine).
FORBIDDEN = re.compile(r"\bcaus\w*", re.IGNORECASE)


def forbidden_words(text: str) -> list[str]:
    """The forbidden words ``text`` uses (empty if none)."""
    return FORBIDDEN.findall(text)


def check_wording(text: str) -> str:
    """Return ``text``; raise if it uses a forbidden word (see ``FORBIDDEN``)."""
    found = forbidden_words(text)
    if found:
        raise ValueError(f"Explanation text must not use {found}: say '{HIGHER}' instead")
    return text
