"""Types and text shared by the served models, the API and the Streamlit app.

Only standard-library imports at runtime: the app is a thin client of the API.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # the Streamlit app imports this module; keep its imports light
    from lungrisk.explain.runs import StageRun

# ctnodule: the nodule malignancy model (lungrisk.ct.train.NODULE_STAGE; a test checks
# they agree). Fusion last: it depends on the others.
NODULE_STAGE = "ctnodule"
STAGES = ("clinical", "ct", NODULE_STAGE, "fusion")

BANNER = "Research decision-support prototype, not for clinical use"
DISCLAIMER = (
    "Research prototype. Not a medical device and not for clinical use: do not use it to "
    "screen, diagnose or treat anyone. Probabilities come from models trained on a "
    "research dataset and are not validated for any patient population."
)


@dataclass
class Prediction:
    probability: float
    base_value: float | None = None  # SHAP reference (log-odds)
    contributions: dict[str, float] | None = None  # SHAP value per input (log-odds)
    warnings: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)  # stage-specific extras


@dataclass(frozen=True)
class InputField:
    name: str
    kind: str  # "numeric" | "categorical"
    categories: tuple[str, ...] = ()  # categories seen in training (categorical only)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "categories": list(self.categories)}


def run_metrics(run: StageRun, keys: tuple[str, ...]) -> dict[str, Any]:
    """The run's saved evaluation (AUC with CI, Brier, n) for those of ``keys`` it has.

    Fusion runs also record ``auc_difference`` (fusion minus each single stage, on test).
    """
    path = run.run_dir / "metrics.json"
    if not path.is_file():
        return {}
    metrics = json.loads(path.read_text(encoding="utf-8"))
    out = {k: metrics[k] for k in keys if k in metrics}
    if isinstance(metrics.get("auc_difference"), dict):
        out["auc_difference"] = metrics["auc_difference"]
    return out
