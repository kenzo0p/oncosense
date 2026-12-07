"""Stage 4, tabular: SHAP explanations of the Stage 1 clinical and Stage 3 fusion models.

    make explain-tabular   # = python -m lungrisk.explain.tabular --config configs/explain.yaml

SHAP values (Lundberg SM, Lee S-I. A unified approach to interpreting model predictions.
NeurIPS 2017, arXiv:1705.07874) split one patient's model output into one contribution
per feature. Here they are in log-odds, the models' raw output, and add up exactly:

    base_value + sum(patient's SHAP values) = logit(patient's predicted probability)

``base_value`` is the mean log-odds over the reference (background) patients.

* Logistic regression (clinical baseline, fusion): linear SHAP with independent
  features (``shap.LinearExplainer``), i.e. ``coef_j * (x_j - mean(x_j))`` on the model's
  preprocessed inputs.
* XGBoost (clinical): ``shap.TreeExplainer``, interventional TreeSHAP (Lundberg SM, Erion
  G, Chen H, et al. From local explanations to global understanding with explainable AI
  for trees. Nat Mach Intell. 2020;2:56-67. doi:10.1038/s42256-019-0138-9).

Protocol: the explained run is ``explain.<model>_run`` (``latest`` or a run folder name).
For Stage 1, ``explain.clinical_model`` picks which of the run's saved models: ``primary``
(the one Stage 3 and the API use) or a model name, e.g. ``xgboost`` for TreeSHAP when the
primary model is the logistic regression. The background is up to
``explain.background_size`` of that run's *training* patients (seeded sample); the
explained patients are its test patients. The reloaded model must reproduce the run's
saved test results (the primary model: each saved test probability; another model: its
test AUC and Brier score in the run's ``metrics.json``), else the run is refused (the
data or model changed since). Derived columns (missing indicators, one-hot categories)
are summed back to their clinical feature, which SHAP's additivity allows.

SHAP values describe the model, not biology: a positive value means the feature, at this
patient's value, is associated with higher predicted risk in this model (see
``lungrisk.explain.wording``; every output uses that wording).

Figures: per model, a global summary (beeswarm: one dot per test patient and feature) and,
for up to ``explain.waterfall_max_patients`` test patients, a waterfall plot: from the
reference patients' average log-odds, each feature's contribution, to the patient's
log-odds.

Writes ``importance.json`` (mean |SHAP| per feature, aggregate only) and
``figures/importance_<model>.png`` to ``reports/runs/<run>/``. Per-patient SHAP values
(``<model>_shap.csv``), summary plots and waterfalls (``waterfalls/<model>_<i>.png``) go
to ``data/processed/explanations/<run>/`` (gitignored; never reports/). Tabular only:
must not import torch (see CLAUDE.md). Tests in ``tests/test_explain.py`` and
``tests/test_explain_tabular.py``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

import joblib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline

from lungrisk.clinical.data import load_source_table, prepare_clinical_frame
from lungrisk.clinical.features import feature_groups
from lungrisk.clinical.model import PlattCalibrated
from lungrisk.common.config import load_config
from lungrisk.common.log import get_logger
from lungrisk.common.predictions import OOF, PROB_COL, SPLIT_COL, TEST, load_predictions
from lungrisk.common.tracking import start_run
from lungrisk.explain.runs import LATEST, StageRun, explanations_dir, resolve_stage_run
from lungrisk.explain.wording import DISCLAIMER, HIGHER, LOWER, SHAP_INTERPRETATION
from lungrisk.fusion.calibration import base_estimator, calibration_method
from lungrisk.fusion.stacking import combine_predictions, prob_column

logger = get_logger(__name__)

MODELS = ("clinical", "fusion")
BASE_VALUE_COL = "base_value"
PRIMARY = "primary"  # explain.clinical_model: the run's primary model
WATERFALL_COL = "waterfall_path"
DEFAULT_WATERFALLS = 20  # explain.waterfall_max_patients when unset
METRIC_TOLERANCE = 1e-6  # test AUC / Brier of a reloaded non-primary Stage 1 model


@dataclass
class ShapValues:
    values: pd.DataFrame  # one row per explained row, one column per (grouped) feature
    base_value: float  # mean log-odds over the background
    margin: np.ndarray  # the model's log-odds for each explained row


@dataclass
class ModelExplanation:
    model: str  # "clinical" | "fusion"
    run_name: str  # the explained run
    method: str
    shap: ShapValues
    features: pd.DataFrame  # raw input values of the explained patients (for plots)
    labels: np.ndarray
    probs: np.ndarray
    # Kept in memory only (for checks): the training patients used as the SHAP reference.
    background_patients: set[Any] = field(repr=False)
    model_name: str = ""  # the explained estimator, e.g. "xgboost" (Stage 1)

    @property
    def n_background(self) -> int:
        return len(self.background_patients)


@dataclass
class TabularExplainResult:
    run_dir: Path
    importance: dict[str, pd.Series]  # model -> mean |SHAP| per feature
    explained_runs: dict[str, str]
    # Per-patient outputs (gitignored); kept out of reports/.
    shap_paths: dict[str, Path] = field(repr=False)


# --- core transforms -----------------------------------------------------------------


def group_columns(values: pd.DataFrame, groups: Mapping[str, str]) -> pd.DataFrame:
    """Sum columns that belong to the same feature (``groups``: column -> feature).

    Columns keep the order in which their feature first appears. Input is not modified.
    """
    unmapped = [c for c in values.columns if c not in groups]
    if unmapped:
        raise ValueError(f"No feature group for column(s) {unmapped}")
    order = list(dict.fromkeys(groups[c] for c in values.columns))
    return pd.DataFrame(
        {g: values[[c for c in values.columns if groups[c] == g]].sum(axis=1) for g in order},
        index=values.index,
    )


def global_importance(values: pd.DataFrame) -> pd.Series:
    """Mean |SHAP value| per feature over the explained rows, largest first."""
    if values.empty:
        raise ValueError("No SHAP values to summarise")
    if values.isna().any().any():
        raise ValueError("SHAP values contain NaN")
    return values.abs().mean().sort_values(ascending=False).rename("mean_abs_shap")


def _as_frame(data: Any, transformer: Any, index: pd.Index) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.set_axis(index, axis=0)
    names = [str(c) for c in transformer.get_feature_names_out()]
    return pd.DataFrame(np.asarray(data, dtype=float), columns=names, index=index)


def explain_pipeline(
    pipe: Pipeline,
    background: pd.DataFrame,
    X: pd.DataFrame,
    *,
    groups: Mapping[str, str] | None = None,
) -> ShapValues:
    """SHAP values (log-odds) of a fitted ``Pipeline(... -> model)`` for the rows of ``X``.

    The final step is explained on the preprocessed inputs; ``groups`` then sums derived
    columns back to input features. Raises if the values do not add up to the model's
    output (``base_value + row sum == log-odds``).
    """
    import shap  # heavy import; keep it local

    if background.empty or X.empty:
        raise ValueError("Background and explained rows must not be empty")
    pre, model = pipe[:-1], pipe[-1]
    # A Platt-recalibrated model is a linear map of its estimator's log-odds
    # (intercept + slope * margin): explain the estimator, then apply the same map.
    slope, shift = 1.0, 0.0
    if isinstance(model, PlattCalibrated):
        slope, shift, model = model.slope_, model.intercept_, model.estimator
    # Feed the model what it was fitted on (a DataFrame only if the preprocessing returns
    # one); the frames are for column names.
    bg_in, x_in = pre.transform(background), pre.transform(X)
    bg = _as_frame(bg_in, pre, background.index)
    xt = _as_frame(x_in, pre, X.index)

    if isinstance(model, LogisticRegression):
        explainer = shap.LinearExplainer(model, shap.maskers.Independent(bg, max_samples=len(bg)))
        margin = model.decision_function(x_in)
    elif type(model).__name__ == "XGBClassifier":
        explainer = shap.TreeExplainer(
            model, data=bg, feature_perturbation="interventional", model_output="raw"
        )
        margin = model.predict(x_in, output_margin=True)
    else:
        raise TypeError(f"No SHAP explainer set up for {type(model).__name__}")

    explanation = explainer(x_in)
    values = slope * pd.DataFrame(np.asarray(explanation.values), index=X.index, columns=xt.columns)
    base = shift + slope * np.ravel(np.asarray(explanation.base_values, dtype=float))
    if not np.allclose(base, base[0]):
        raise RuntimeError("SHAP base value differs between rows")
    margin = shift + slope * np.asarray(margin, dtype=float)
    if not np.allclose(base[0] + values.sum(axis=1).to_numpy(), margin, rtol=1e-4, atol=1e-4):
        raise RuntimeError("SHAP values do not add up to the model output")
    if groups is not None:
        values = group_columns(values, groups)
    return ShapValues(values=values, base_value=float(base[0]), margin=margin)


# --- loading each explained model with exactly its training / test patients --------


def sample_background(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if n < 1:
        raise ValueError("explain.background_size must be >= 1")
    return frame if len(frame) <= n else frame.sample(n=n, random_state=seed)


def check_reproduces(run: StageRun, probs: np.ndarray, saved: np.ndarray) -> None:
    worst = float(np.max(np.abs(probs - saved)))
    if worst > 1e-5:
        raise ValueError(
            f"The {run.stage} model of run {run.name!r} does not reproduce its saved test "
            f"predictions (max difference {worst:.2g}): its data or model changed since"
        )


def check_reproduces_metrics(
    run: StageRun, model_name: str, y_true: np.ndarray, probs: np.ndarray
) -> None:
    """A Stage 1 model other than the primary one has no saved per-patient probabilities:
    its test AUC and Brier score must match those in the run's ``metrics.json``."""
    path = run.run_dir / "metrics.json"
    metrics = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    saved = metrics.get(f"test_{model_name}")
    if not saved:
        raise ValueError(f"Run {run.name!r} has no test metrics for model {model_name!r}")
    now = {"auc": roc_auc_score(y_true, probs), "brier": brier_score_loss(y_true, probs)}
    worst = max(abs(now[k] - float(saved[k])) for k in now)
    if worst > METRIC_TOLERANCE:
        raise ValueError(
            f"Model {model_name!r} of run {run.name!r} does not reproduce its saved test AUC "
            f"and Brier score (max difference {worst:.2g}): its data or model changed since"
        )


def clinical_model_choice(run: StageRun, name: str | None) -> tuple[str, Path, bool]:
    """``(model name, model file, is the primary model)`` for ``explain.clinical_model``."""
    primary = str(run.artifacts.get("primary_model") or run.artifacts.get("model_type") or "")
    if name in (None, PRIMARY) or name == primary:
        return primary or PRIMARY, run.model_path, True
    paths = run.artifacts.get("model_paths") or {}
    if name not in paths:
        raise ValueError(
            f"Stage 1 run {run.name!r} has no saved model {name!r} (saved: {sorted(paths)}); "
            f"set explain.clinical_model to '{PRIMARY}' or one of those"
        )
    path = Path(paths[name])
    if not path.is_file():
        raise FileNotFoundError(f"Stage 1 run {run.name!r}: model file {path} not found")
    return str(name), path, False


def _split_ids(run: StageRun, patient_col: str) -> tuple[pd.Series, pd.DataFrame]:
    preds = run.predictions
    return preds.loc[preds[SPLIT_COL] == OOF, patient_col], preds[preds[SPLIT_COL] == TEST]


def explain_clinical(
    cfg: dict[str, Any], run: StageRun, df: pd.DataFrame | None = None
) -> ModelExplanation:
    """SHAP for a Stage 1 run (its ``explain.clinical_model``), on the clinical table
    prepared with that run's settings."""
    patient_col, label_col = cfg["data"]["patient_col"], cfg["data"]["label_col"]
    model_name, model_path, is_primary = clinical_model_choice(
        run, (cfg.get("explain") or {}).get("clinical_model", PRIMARY)
    )
    scfg, feats = run.config, run.config["features"]
    numeric, categorical = list(feats.get("numeric") or []), list(feats.get("categorical") or [])
    feature_cols = numeric + categorical
    raw, _ = load_source_table(scfg, df)  # the run's data source, mapped to the schema
    frame = prepare_clinical_frame(
        raw,
        patient_col=patient_col,
        label_col=label_col,
        numeric=numeric,
        categorical=categorical,
        pack_years_from=feats.get("pack_years_from"),
    ).set_index(patient_col)

    train_ids, test = _split_ids(run, patient_col)
    absent = set(run.predictions[patient_col]) - set(frame.index)
    if absent:
        raise ValueError(f"{len(absent)} patient(s) of run {run.name!r} are not in the table")
    if not (frame.loc[test[patient_col], label_col].to_numpy() == test[label_col].to_numpy()).all():
        raise ValueError(f"Labels in the clinical table differ from run {run.name!r}")

    pipe = joblib.load(model_path)
    X = frame.loc[test[patient_col], feature_cols]
    probs = pipe.predict_proba(X)[:, 1]
    if is_primary:
        check_reproduces(run, probs, test[PROB_COL].to_numpy())
    else:
        check_reproduces_metrics(run, model_name, test[label_col].to_numpy(), probs)
    background = sample_background(
        frame.loc[train_ids, feature_cols], int(cfg["explain"]["background_size"]), cfg["seed"]
    )
    values = explain_pipeline(
        pipe, background, X, groups=feature_groups(pipe.named_steps["preprocess"])
    )
    model_type = type(base_estimator(pipe[-1])).__name__
    return ModelExplanation(
        model="clinical",
        run_name=run.name,
        method=(
            "TreeSHAP (shap.TreeExplainer, interventional)"
            if model_type == "XGBClassifier"
            else "linear SHAP"
        ),
        shap=values,
        features=X,
        labels=test[label_col].to_numpy(),
        probs=probs,
        background_patients=set(background.index),
        model_name=model_name,
    )


def explain_fusion(
    cfg: dict[str, Any], run: StageRun, df: pd.DataFrame | None = None
) -> ModelExplanation:
    """SHAP for a Stage 3 run: how much each input stage moved each patient's risk."""
    del df  # fusion reads its inputs from the run's recorded prediction files
    patient_col, label_col = cfg["data"]["patient_col"], cfg["data"]["label_col"]
    inputs = {s: Path(p) for s, p in run.artifacts["inputs"].items()}
    wide = combine_predictions(
        {
            s: load_predictions(p, patient_col=patient_col, label_col=label_col)
            for s, p in inputs.items()
        },
        patient_col=patient_col,
        label_col=label_col,
    ).set_index(patient_col)
    features = list(run.artifacts["input_features"])
    train_ids, test = _split_ids(run, patient_col)

    pipe = joblib.load(run.model_path)
    X = wide.loc[test[patient_col], features]
    probs = pipe.predict_proba(X)[:, 1]
    check_reproduces(run, probs, test[PROB_COL].to_numpy())
    background = sample_background(
        wide.loc[train_ids, features], int(cfg["explain"]["background_size"]), cfg["seed"]
    )
    groups = {prob_column(s): s for s in inputs}
    method = "linear SHAP"
    explained = pipe
    if calibration_method(pipe) == "isotonic":
        # A step map is not additive in log-odds: explain the stacker before it. It keeps
        # the order of the patients' risks, not their size.
        explained = Pipeline([*pipe[:-1].steps, ("model", base_estimator(pipe[-1]))])
        method = "linear SHAP of the stacker's log-odds (before isotonic recalibration)"
    values = explain_pipeline(explained, background, X, groups=groups)
    return ModelExplanation(
        model="fusion",
        run_name=run.name,
        method=method,
        shap=values,
        features=X.rename(columns=groups),
        labels=test[label_col].to_numpy(),
        probs=probs,
        background_patients=set(background.index),
        model_name="logistic stacker",
    )


EXPLAINERS: dict[str, Callable[..., ModelExplanation]] = {
    "clinical": explain_clinical,
    "fusion": explain_fusion,
}


# --- plots -------------------------------------------------------------------------


def plot_importance(importance: pd.Series, path: str | Path, *, title: str) -> Path:
    """Horizontal bar chart of mean |SHAP| (aggregate; safe for reports/)."""
    imp = importance.iloc[::-1]
    fig = Figure(figsize=(6, 0.4 * len(imp) + 1.5), layout="constrained")
    ax = fig.subplots()
    ax.barh([str(i) for i in imp.index], imp.to_numpy(), color="tab:blue")
    ax.set_xlabel("Mean |SHAP value| (log-odds)")
    ax.set_title(title)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    return path


def plot_shap_summary(
    values: pd.DataFrame, features: pd.DataFrame, path: str | Path, *, title: str, seed: int
) -> Path:
    """One dot per patient and feature (per-patient: never save to reports/).

    Numeric features are coloured by the patient's rank on that feature (blue low, red
    high); categorical ones are grey.
    """
    order = global_importance(values).index[::-1]
    rng = np.random.default_rng(seed)
    fig = Figure(figsize=(7, 0.5 * len(order) + 1.5), layout="constrained")
    ax = fig.subplots()
    for y, name in enumerate(order):
        x = values[name].to_numpy()
        raw = pd.to_numeric(features[name], errors="coerce") if name in features else None
        if raw is not None and raw.notna().any():
            color = raw.rank(pct=True).to_numpy()
            kwargs = {"c": color, "cmap": "coolwarm", "vmin": 0, "vmax": 1}
        else:
            kwargs = {"color": "grey"}
        ax.scatter(x, y + rng.uniform(-0.25, 0.25, size=len(x)), s=8, alpha=0.7, **kwargs)
    ax.axvline(0, color="black", linewidth=0.5)
    ax.set_yticks(range(len(order)), [str(n) for n in order])
    ax.set_xlabel(f"SHAP value (log-odds); right = {HIGHER}")
    ax.set_title(title)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    return path


def format_feature_value(value: Any) -> str:
    """A patient's input value for a plot label (``missing`` for NaN)."""
    if value is None or (isinstance(value, float | np.floating) and np.isnan(value)):
        return "missing"
    if isinstance(value, float | np.floating):
        return f"{float(value):.3g}"
    return str(value)


def waterfall_steps(
    values: pd.Series,
    base_value: float,
    *,
    feature_values: pd.Series | None = None,
    max_display: int = 10,
) -> pd.DataFrame:
    """The bars of one patient's waterfall, bottom to top: ``label, value, start, end``.

    The largest |SHAP| features are shown one by one (largest at the top); the rest are
    summed into one ``N other features`` bar at the bottom. The first bar starts at
    ``base_value``; the last ends at ``base_value + sum(values)`` (the patient's log-odds).
    Inputs are not modified.
    """
    if values.empty:
        raise ValueError("No SHAP values to plot")
    if values.isna().any() or not np.isfinite(base_value):
        raise ValueError("SHAP values and the base value must be finite")
    if int(max_display) < 1:
        raise ValueError("max_display must be >= 1")
    order = values.abs().sort_values(ascending=False, kind="stable").index
    shown, rest = list(order[: int(max_display)]), list(order[int(max_display) :])

    def label(name: Any) -> str:
        if feature_values is None or name not in feature_values.index:
            return str(name)
        return f"{name} = {format_feature_value(feature_values[name])}"

    bars = [(label(n), float(values[n])) for n in reversed(shown)]  # smallest at the bottom
    if rest:
        bars.insert(0, (f"{len(rest)} other features", float(values[rest].sum())))
    ends = float(base_value) + np.cumsum([v for _, v in bars])
    starts = np.concatenate([[float(base_value)], ends[:-1]])
    return pd.DataFrame(
        {"label": [b[0] for b in bars], "value": [b[1] for b in bars], "start": starts, "end": ends}
    )


def plot_waterfall(
    values: pd.Series,
    base_value: float,
    path: str | Path | BinaryIO,
    *,
    title: str,
    feature_values: pd.Series | None = None,
    max_display: int = 10,
    note: str | None = None,
) -> Path | BinaryIO:
    """One patient's SHAP waterfall (per-patient: never save to reports/). ``path`` may be
    a binary file object (PNG written to it; the API returns it without saving).

    Red bars are features whose value is associated with higher predicted risk for this
    patient, blue ones with lower; they add up from the reference average (bottom) to the
    patient's log-odds (top)."""
    from matplotlib.patches import Patch

    steps = waterfall_steps(
        values, base_value, feature_values=feature_values, max_display=max_display
    )
    output = float(steps["end"].iloc[-1])
    fig = Figure(figsize=(7.5, 0.45 * len(steps) + 2.4), layout="constrained")
    ax = fig.subplots()
    colors = np.where(steps["value"] >= 0, "#d62728", "#1f77b4")
    y = np.arange(len(steps))
    ax.barh(y, steps["value"], left=steps["start"], color=colors, height=0.6)
    edges = steps[["start", "end"]].to_numpy()
    lo, hi = float(min(edges.min(), base_value)), float(max(edges.max(), base_value))
    span = max(hi - lo, 1e-6)
    ax.set_xlim(lo - 0.18 * span, hi + 0.18 * span)  # room for the value labels
    for yi, (v, end) in enumerate(zip(steps["value"], steps["end"], strict=True)):
        ax.text(
            end + (0.01 if v >= 0 else -0.01) * span,
            yi,
            f"{v:+.3f}",
            va="center",
            ha="left" if v >= 0 else "right",
            fontsize="small",
        )
    ax.axvline(base_value, color="grey", linestyle="--", linewidth=0.8)
    ax.axvline(output, color="black", linewidth=0.8)
    ax.set_yticks(y, steps["label"])
    ax.set_xlabel(
        "Log-odds of predicted risk\n"
        f"reference average {base_value:.2f} (dashed) -> this patient {output:.2f} (solid): "
        f"predicted risk {1 / (1 + np.exp(-output)):.1%}",
        fontsize="small",
    )
    ax.legend(
        handles=[Patch(color="#d62728", label=HIGHER), Patch(color="#1f77b4", label=LOWER)],
        loc="lower right",
        fontsize="small",
    )
    ax.set_title(title)
    if note:
        fig.supxlabel(note, fontsize="small")
    if hasattr(path, "write"):
        fig.savefig(path, dpi=150, format="png")
        return path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    return path


# --- run -----------------------------------------------------------------------------


def waterfall_count(cfg: dict[str, Any]) -> int | None:
    """``explain.waterfall_max_patients``: how many test patients get a waterfall plot
    (``None``: all; 0: none)."""
    ecfg = cfg.get("explain") or {}
    n = ecfg.get("waterfall_max_patients", DEFAULT_WATERFALLS)
    if n is None:
        return None
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("explain.waterfall_max_patients must be a whole number >= 0 or null")
    return n


def _models(cfg: dict[str, Any]) -> list[str]:
    models = list((cfg.get("explain") or {}).get("tabular_models") or MODELS)
    unknown = sorted(set(models) - set(MODELS))
    if unknown or len(set(models)) != len(models):
        raise ValueError(f"explain.tabular_models must be distinct values of {MODELS}")
    return models


def explain_tabular(
    cfg: dict[str, Any], clinical_df: pd.DataFrame | None = None
) -> TabularExplainResult:
    """Explain each model in ``explain.tabular_models``. ``clinical_df`` is for tests."""
    patient_col, label_col = cfg["data"]["patient_col"], cfg["data"]["label_col"]
    ecfg = cfg["explain"]
    models = _models(cfg)
    n_waterfalls = waterfall_count(cfg)
    out_root = explanations_dir(cfg)
    # Everything that can refuse a run happens before start_run (no empty run folder).
    runs = {m: resolve_stage_run(cfg, m, ecfg.get(f"{m}_run", LATEST)) for m in models}
    explanations = {m: EXPLAINERS[m](cfg, runs[m], clinical_df) for m in models}

    name = f"{cfg.get('run_name', 'explain')}_tabular"
    with start_run(cfg, name=name) as run:
        out_dir = out_root / run.dir.name
        importance, shap_paths, summary = {}, {}, {}
        for m, exp in explanations.items():
            imp = global_importance(exp.shap.values)
            importance[m] = imp
            title = f"{m} model ({exp.model_name}, {exp.run_name})"
            plot_importance(imp, run.figures_dir / f"importance_{m}.png", title=title)
            summary[m] = {
                "explained_run": exp.run_name,
                "model_name": exp.model_name,
                "method": exp.method,
                "interpretation": SHAP_INTERPRETATION,
                "output": "log-odds",
                "base_value": exp.shap.base_value,
                "n_explained_patients": len(exp.shap.values),
                "n_background_patients": exp.n_background,
                "mean_abs_shap": imp.to_dict(),
            }
            logger.info(
                "%s (%s): top features %s",
                m,
                exp.run_name,
                ", ".join(f"{k} {v:.3f}" for k, v in imp.head(5).items()),
            )

            per_patient = pd.DataFrame(
                {
                    patient_col: exp.shap.values.index.to_numpy(),
                    label_col: exp.labels,
                    PROB_COL: exp.probs,
                    BASE_VALUE_COL: exp.shap.base_value,
                }
            )
            per_patient = pd.concat(
                [per_patient, exp.shap.values.reset_index(drop=True).add_prefix("shap_")], axis=1
            )
            out_dir.mkdir(parents=True, exist_ok=True)
            plot_shap_summary(
                exp.shap.values,
                exp.features,
                out_dir / f"{m}_shap_summary.png",
                title=f"SHAP summary: {title}",
                seed=cfg["seed"],
            )
            # Waterfalls for the first test patients (file names carry no patient ID).
            n_plots = (
                len(per_patient) if n_waterfalls is None else min(n_waterfalls, len(per_patient))
            )
            per_patient[WATERFALL_COL] = ""
            for i in range(n_plots):
                per_patient.loc[i, WATERFALL_COL] = str(
                    plot_waterfall(
                        exp.shap.values.iloc[i],
                        exp.shap.base_value,
                        out_dir / "waterfalls" / f"{m}_{i:04d}.png",
                        title=f"{m} model ({exp.model_name}): test patient {i + 1}",
                        feature_values=exp.features.iloc[i],
                        note=exp.method if "before" in exp.method else None,
                    )
                )
            summary[m]["n_waterfall_plots"] = n_plots
            shap_paths[m] = out_dir / f"{m}_shap.csv"
            per_patient.to_csv(shap_paths[m], index=False)
        run.save_metrics(summary, filename="importance.json")
        run.save_metrics(
            {
                "explanations_dir": str(out_dir),
                "explained_runs": {m: r.name for m, r in runs.items()},
            },
            filename="artifacts.json",
        )

    return TabularExplainResult(
        run_dir=run.dir,
        importance=importance,
        explained_runs={m: r.name for m, r in runs.items()},
        shap_paths=shap_paths,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="SHAP explanations for Stage 1 and Stage 3.")
    parser.add_argument("--config", default="configs/explain.yaml", help="YAML config path")
    args = parser.parse_args(argv)

    result = explain_tabular(load_config(args.config))
    for model, imp in result.importance.items():
        print(f"{model} ({result.explained_runs[model]}): mean |SHAP| (log-odds)")
        for feature, value in imp.items():
            print(f"  {feature:30s} {value:.4f}")
    print(f"Run folder: {result.run_dir}")
    print(f"{DISCLAIMER} {SHAP_INTERPRETATION}")


if __name__ == "__main__":
    main()
