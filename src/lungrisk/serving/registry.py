"""Which trained runs the API serves (``serving`` in ``configs/serving.yaml``), and whether
they belong together.

Each stage is ``latest``, a run folder name, or ``null`` (not served). A stage that cannot
be loaded (no run yet, missing files, a model that no longer reproduces its saved
predictions) is reported as unavailable with the reason; the others are still served.
Fusion is only served when the clinical and CT runs being served are exactly the runs it
was trained on, since its weights are only meaningful for those models' outputs.

Tests in ``tests/test_api.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from lungrisk.common.config import ConfigError
from lungrisk.common.log import get_logger
from lungrisk.explain.runs import LATEST, StageRun, resolve_stage_run
from lungrisk.serving.common import NODULE_STAGE, STAGES

logger = get_logger(__name__)


@dataclass
class StageStatus:
    available: bool
    run: str | None = None
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"available": self.available, "run": self.run, "reason": self.reason}


@dataclass
class ServedModels:
    models: dict[str, Any] = field(default_factory=dict)  # stage -> served model
    status: dict[str, StageStatus] = field(default_factory=dict)

    def get(self, stage: str) -> Any | None:
        return self.models.get(stage)

    def close(self) -> None:
        for model in self.models.values():
            close = getattr(model, "close", None)
            if close is not None:
                close()


def serving_settings(cfg: dict[str, Any]) -> dict[str, Any]:
    scfg = cfg.get("serving")
    if not isinstance(scfg, dict):
        raise ConfigError("Missing 'serving' section (see configs/serving.yaml)")
    return scfg


def _load(stage: str, run: StageRun, cfg: dict[str, Any], served: dict[str, StageStatus]) -> Any:
    scfg = serving_settings(cfg)
    explain = bool(scfg.get("explain", True))
    background_size = int(scfg.get("background_size", 200))
    seed = int(cfg["seed"])
    if stage == "clinical":
        from lungrisk.serving.tabular import load_clinical_model

        return load_clinical_model(run, explain=explain, background_size=background_size, seed=seed)
    if stage == "fusion":
        from lungrisk.common.predictions import run_name_from_prediction_path
        from lungrisk.serving.tabular import FusionModel

        for input_stage, path in run.artifacts["inputs"].items():
            wanted = run_name_from_prediction_path(path, input_stage)
            status = served.get(input_stage)
            if status is None or not status.available:
                raise ValueError(
                    f"fusion run {run.name!r} needs {input_stage} run {wanted!r}, but no "
                    f"{input_stage} model is served"
                )
            if status.run != wanted:
                raise ValueError(
                    f"fusion run {run.name!r} was trained on {input_stage} run {wanted!r}, "
                    f"but {status.run!r} is served; set serving.{input_stage}_run: {wanted}"
                )
        return FusionModel(run, explain=explain, background_size=background_size, seed=seed)
    if stage in ("ct", NODULE_STAGE):
        from lungrisk.serving.ct_service import CTModel, NoduleModel

        ccfg = scfg.get("ct") or {}  # worker, upload and timeout settings of both CT models
        worker = {
            "device": str(ccfg.get("device", "auto")),
            "max_upload_bytes": int(float(ccfg.get("max_upload_mb", 1024)) * 2**20),
            "timeout_s": float(ccfg.get("timeout_s", 600)),
            "start_timeout_s": float(ccfg.get("start_timeout_s", 300)),
        }
        if stage == "ct":
            return CTModel(run, **worker, verify_patients=int(ccfg.get("verify_patients", 4)))
        ncfg = scfg.get(NODULE_STAGE) or {}
        return NoduleModel(
            run,
            **worker,
            verify_patches=int(ncfg.get("verify_patches", 8)),
            max_nodules=int(ncfg.get("max_nodules", 10)),
            target_layer=str(ncfg.get("target_layer", "layer4")),
        )
    raise ValueError(f"Unknown stage {stage!r}")


def load_models(cfg: dict[str, Any]) -> ServedModels:
    """Load every configured stage; failures become unavailable stages with a reason."""
    scfg = serving_settings(cfg)
    served = ServedModels()
    for stage in STAGES:
        spec = scfg.get(f"{stage}_run", LATEST)
        if spec is None:
            served.status[stage] = StageStatus(False, reason=f"serving.{stage}_run is null")
            continue
        run_name = None
        try:
            run = resolve_stage_run(cfg, stage, spec, section="serving")
            run_name = run.name
            served.models[stage] = _load(stage, run, cfg, served.status)
        except Exception as exc:  # report it and keep serving the other stages
            reason = f"{type(exc).__name__}: {exc}"
            logger.warning("Not serving %s: %s", stage, reason)
            served.status[stage] = StageStatus(False, run=run_name, reason=reason)
            continue
        served.status[stage] = StageStatus(True, run=run_name)
        logger.info("Serving %s run %s", stage, run_name)
    return served
