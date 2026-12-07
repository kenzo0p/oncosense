"""Serve the Stage 1 clinical and Stage 3 fusion models (API process: must not import torch).

Each model is a trained run (see ``lungrisk.explain.runs``), loaded with exactly the
settings it was trained with. Requests are validated against those settings: the
clinical model takes the raw input columns of its run (with pack-years derived as in
training), the fusion model one probability per input stage.

When the run's data is available locally (the clinical table; the fusion inputs'
prediction files) the model is *verified*: it must reproduce the run's saved test
predictions, else loading fails. Explanations are then on: SHAP values (log-odds) per
request against a seeded sample of the run's training patients, as in Stage 4. Without
the data the model still predicts, reported as not verified and without explanations.

Tests in ``tests/test_serving_tabular.py``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from lungrisk.clinical.data import (
    PACK_YEARS_COL,
    load_source_table,
    prepare_clinical_frame,
    read_source_table,
)
from lungrisk.clinical.features import MISSING_CATEGORY, feature_groups, validate_schema
from lungrisk.clinical.model import PlattCalibrated
from lungrisk.common.log import get_logger
from lungrisk.common.predictions import (
    OOF,
    PROB_COL,
    SPLIT_COL,
    TEST,
    load_predictions,
    run_name_from_prediction_path,
)
from lungrisk.explain.runs import StageRun
from lungrisk.explain.tabular import check_reproduces, explain_pipeline, sample_background
from lungrisk.fusion.calibration import base_estimator, calibration_method
from lungrisk.fusion.stacking import combine_predictions, prob_column
from lungrisk.serving.common import InputField, Prediction, run_metrics

logger = get_logger(__name__)

# Placeholder ID / label columns so a request row can go through the training-time
# validation and transforms (prepare_clinical_frame); never returned or stored.
_REQUEST_ID, _REQUEST_LABEL = "__request_id__", "__request_label__"
# Summary metrics of a run shown next to each prediction (keys of its metrics.json).
CLINICAL_METRICS = ("test", "cv_oof")
FUSION_METRICS = ("test", "cv_oof", "test_clinical_only", "test_ct_only")


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


class ClinicalModel:
    """A Stage 1 run: validate raw inputs, predict, explain."""

    stage = "clinical"

    def __init__(
        self,
        run: StageRun,
        *,
        table: pd.DataFrame | None = None,
        explain: bool = True,
        background_size: int = 200,
        seed: int = 0,
    ) -> None:
        self.run = run
        feats = run.config["features"]
        self.numeric = list(feats.get("numeric") or [])
        self.categorical = list(feats.get("categorical") or [])
        self.pack_years_from = feats.get("pack_years_from")
        self.pipe = joblib.load(run.model_path)
        self.groups = feature_groups(self.pipe.named_steps["preprocess"])
        self.inputs = self._input_fields()
        self.background: pd.DataFrame | None = None
        self.verified, self.note = False, "clinical table not available"
        if table is not None:
            self._verify(table, background_size if explain else None, seed)

    @property
    def model_type(self) -> str:
        model = self.pipe[-1]
        if isinstance(model, PlattCalibrated):
            return f"{type(model.estimator).__name__} (Platt-recalibrated)"
        return type(model).__name__

    def _input_fields(self) -> list[InputField]:
        names = [c for c in self.numeric if not (self.pack_years_from and c == PACK_YEARS_COL)]
        if self.pack_years_from:
            for source in (
                self.pack_years_from["cigarettes_per_day"],
                self.pack_years_from["years_smoked"],
            ):
                if source not in names:
                    names.append(source)
        fields = [InputField(n, "numeric") for n in names]
        if self.categorical:
            pre = self.pipe.named_steps["preprocess"]
            encoder = pre.named_transformers_["cat"].named_steps["onehot"]
            for col, cats in zip(self.categorical, encoder.categories_, strict=True):
                seen = tuple(str(c) for c in cats if c != MISSING_CATEGORY)
                fields.append(InputField(col, "categorical", seen))
        return fields

    def _prepare(self, raw: pd.DataFrame) -> pd.DataFrame:
        schema = self.run.config.get("schema")
        if schema is not None:  # the run's schema codings and ranges apply to requests too
            raw, _ = validate_schema(raw, ranges=schema.get("ranges") or {}, out_of_range="raise")
        return prepare_clinical_frame(
            raw,
            patient_col=_REQUEST_ID,
            label_col=_REQUEST_LABEL,
            numeric=self.numeric,
            categorical=self.categorical,
            pack_years_from=self.pack_years_from,
        )

    def _verify(self, table: pd.DataFrame, background_size: int | None, seed: int) -> None:
        patient_col, label_col = (
            self.run.config["data"]["patient_col"],
            self.run.config["data"]["label_col"],
        )
        table, _ = load_source_table(self.run.config, table)  # mapped as in training
        frame = prepare_clinical_frame(
            table,
            patient_col=patient_col,
            label_col=label_col,
            numeric=self.numeric,
            categorical=self.categorical,
            pack_years_from=self.pack_years_from,
        ).set_index(patient_col)
        preds = self.run.predictions
        absent = set(preds[patient_col]) - set(frame.index)
        if absent:
            raise ValueError(
                f"{len(absent)} patient(s) of run {self.run.name!r} are not in the clinical table"
            )
        features = self.numeric + self.categorical
        test = preds[preds[SPLIT_COL] == TEST]
        if not (
            frame.loc[test[patient_col], label_col].to_numpy() == test[label_col].to_numpy()
        ).all():
            raise ValueError(f"Labels in the clinical table differ from run {self.run.name!r}")
        probs = self.pipe.predict_proba(frame.loc[test[patient_col], features])[:, 1]
        check_reproduces(self.run, probs, test[PROB_COL].to_numpy())
        self.verified, self.note = True, None
        if background_size is not None:  # SHAP reference: a seeded sample of training patients
            train_ids = preds.loc[preds[SPLIT_COL] == OOF, patient_col]
            self.background = sample_background(
                frame.loc[train_ids, features], background_size, seed
            )

    def features_frame(self, features: Mapping[str, Any]) -> tuple[pd.DataFrame, list[str]]:
        """One request -> the model's input row (as in training) and warnings.

        Every input field must be sent; ``None`` means unknown (imputed as in training).
        """
        names = [f.name for f in self.inputs]
        unknown = sorted(set(features) - set(names))
        missing = [n for n in names if n not in features]
        if unknown:
            raise ValueError(f"Unknown feature(s) {unknown}; expected {names}")
        if missing:
            raise ValueError(f"Missing feature(s) {missing}; send null for an unknown value")
        warnings = []
        for f in self.inputs:
            value = features[f.name]
            if value is None:
                continue
            if f.kind == "numeric":
                if not _is_number(value) or not math.isfinite(value):
                    raise ValueError(f"'{f.name}' must be a finite number or null")
            else:
                if not isinstance(value, str | int) or isinstance(value, bool):
                    raise ValueError(f"'{f.name}' must be a category (text) or null")
                if str(value) not in f.categories:
                    warnings.append(
                        f"'{f.name}' = {value!r} was not seen in training; the model treats "
                        "it as none of the known categories"
                    )
        raw = pd.DataFrame([{_REQUEST_ID: "request", _REQUEST_LABEL: 0, **dict(features)}])
        X = self._prepare(raw)[self.numeric + self.categorical]
        return X, warnings

    def predict(self, features: Mapping[str, Any], *, explain: bool = True) -> Prediction:
        X, warnings = self.features_frame(features)
        prob = float(self.pipe.predict_proba(X)[:, 1][0])
        out = Prediction(probability=prob, warnings=warnings)
        if explain and self.background is not None:
            values = explain_pipeline(self.pipe, self.background, X, groups=self.groups)
            out.base_value = values.base_value
            out.contributions = {k: float(v) for k, v in values.values.iloc[0].items()}
        return out

    def info(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "run": self.run.name,
            "model_type": self.model_type,
            "verified": self.verified,
            "explanations": self.background is not None,
            "note": self.note,
            "inputs": [f.to_dict() for f in self.inputs],
            # Model features computed from inputs, as in training.
            "derived": (
                {
                    PACK_YEARS_COL: [
                        self.pack_years_from["cigarettes_per_day"],
                        self.pack_years_from["years_smoked"],
                    ]
                }
                if self.pack_years_from and PACK_YEARS_COL in self.numeric
                else {}
            ),
            "metrics": run_metrics(self.run, CLINICAL_METRICS),
        }


class FusionModel:
    """A Stage 3 run: one probability per input stage -> fused probability."""

    stage = "fusion"

    def __init__(
        self, run: StageRun, *, explain: bool = True, background_size: int = 200, seed: int = 0
    ) -> None:
        self.run = run
        self.input_paths = {s: Path(p) for s, p in run.artifacts["inputs"].items()}
        self.input_runs = {
            s: run_name_from_prediction_path(p, s) for s, p in self.input_paths.items()
        }
        self.features = list(run.artifacts["input_features"])
        if self.features != [prob_column(s) for s in self.input_paths]:
            raise ValueError(f"Fusion run {run.name!r}: inputs and input_features disagree")
        self.groups = {prob_column(s): s for s in self.input_paths}
        self.pipe = joblib.load(run.model_path)
        self.calibration = calibration_method(self.pipe)
        # Isotonic recalibration is a step map: SHAP values of the log-odds would not add
        # up to the returned probability, so such runs are served without them.
        explainable = self.calibration != "isotonic"
        self.background: pd.DataFrame | None = None
        self.verified, self.note = False, "input prediction files not available"
        if all(p.is_file() for p in self.input_paths.values()):
            self._verify(background_size if explain and explainable else None, seed)
            if not explainable:
                self.note = "no SHAP values: the fused model is isotonic-recalibrated"

    def _verify(self, background_size: int | None, seed: int) -> None:
        patient_col, label_col = (
            self.run.config["data"]["patient_col"],
            self.run.config["data"]["label_col"],
        )
        wide = combine_predictions(
            {
                s: load_predictions(p, patient_col=patient_col, label_col=label_col)
                for s, p in self.input_paths.items()
            },
            patient_col=patient_col,
            label_col=label_col,
        ).set_index(patient_col)
        preds = self.run.predictions
        test = preds[preds[SPLIT_COL] == TEST]
        probs = self.pipe.predict_proba(wide.loc[test[patient_col], self.features])[:, 1]
        check_reproduces(self.run, probs, test[PROB_COL].to_numpy())
        self.verified, self.note = True, None
        if background_size is not None:  # SHAP reference: a seeded sample of training patients
            train_ids = preds.loc[preds[SPLIT_COL] == OOF, patient_col]
            self.background = sample_background(
                wide.loc[train_ids, self.features], background_size, seed
            )

    def predict(self, probabilities: Mapping[str, Any], *, explain: bool = True) -> Prediction:
        expected = list(self.input_paths)
        if set(probabilities) != set(expected):
            raise ValueError(f"Send one probability for each of {expected}")
        for stage, p in probabilities.items():
            if not _is_number(p) or not 0 <= p <= 1:
                raise ValueError(f"'{stage}' must be a probability in [0, 1]")
        X = pd.DataFrame(
            [{prob_column(s): float(probabilities[s]) for s in expected}], columns=self.features
        )
        out = Prediction(probability=float(self.pipe.predict_proba(X)[:, 1][0]))
        if explain and self.background is not None:
            values = explain_pipeline(self.pipe, self.background, X, groups=self.groups)
            out.base_value = values.base_value
            out.contributions = {k: float(v) for k, v in values.values.iloc[0].items()}
        return out

    def info(self) -> dict[str, Any]:
        lr = base_estimator(self.pipe.named_steps["model"])  # the stacker
        return {
            "stage": self.stage,
            "run": self.run.name,
            "inputs": list(self.input_paths),
            "input_runs": self.input_runs,
            "coefficients": {
                f"logit({c})": float(w) for c, w in zip(self.features, lr.coef_[0], strict=True)
            },
            "calibration": self.calibration,
            "horizon_years": self.run.artifacts.get("horizon_years"),
            "verified": self.verified,
            "explanations": self.background is not None,
            "note": self.note,
            "metrics": run_metrics(self.run, FUSION_METRICS),
        }


def load_clinical_model(
    run: StageRun, *, explain: bool = True, background_size: int = 200, seed: int = 0
) -> ClinicalModel:
    """Load a Stage 1 run, verified against its clinical table when that is available."""
    path = (run.config.get("data") or {}).get("clinical_path")
    table = None
    if path and Path(path).is_file():
        table = read_source_table(run.config)
    else:
        logger.warning("Clinical table not found; serving %s without verification", run.name)
    return ClinicalModel(
        run, table=table, explain=explain, background_size=background_size, seed=seed
    )
