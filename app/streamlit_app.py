"""LungRisk Streamlit app: a thin client of the API (``make api``, then ``make app``).

All models run in the API; this process only sends requests (``LUNGRISK_API_URL``,
default http://127.0.0.1:8000) and shows the answers, so it never loads torch,
xgboost or shap. Entered values and uploaded scans are not stored here.

Research prototype. Not a medical device; not for clinical use.
"""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import streamlit as st

from lungrisk import __version__
from lungrisk.serving import client as api
from lungrisk.serving.common import DISCLAIMER

API_URL_ENV = "LUNGRISK_API_URL"
UNKNOWN = "(unknown)"
TITLES = {"clinical": "Clinical", "ct": "CT scan", "fusion": "Combined"}
SCAN_TYPES = ["nii", "gz", "nrrd", "mha", "zip"]


def show_run_metrics(info: dict[str, Any]) -> None:
    """The served run's held-out test evaluation: AUC with CI, Brier, calibration plot."""
    test = (info.get("metrics") or {}).get("test")
    if not test:
        st.caption("This run has no saved test-set metrics.")
        return
    st.caption(
        f"Run `{info['run']}` on its {test['n']} held-out test patients: AUC {test['auc']:.3f} "
        f"({100 * test['ci_level']:.0f}% CI {test['auc_ci_low']:.3f}-{test['auc_ci_high']:.3f}), "
        f"Brier score {test['brier']:.3f}."
    )
    with st.expander("Calibration on the test patients"):
        png = client.calibration_plot(info["stage"])
        if png is None:
            st.caption("No calibration plot saved for this run.")
        else:
            st.image(png)


def show_result(stage: str) -> None:
    result = st.session_state.get(f"{stage}_result")
    if result is None:
        return
    st.metric("Model probability", f"{result['probability']:.1%}")
    st.caption(
        "The model's output for the outcome as defined in its training dataset; it is not "
        "a calibrated risk for any population outside that dataset."
    )
    for warning in result.get("warnings") or []:
        st.warning(warning)
    if not result.get("verified"):
        st.info(
            "This model was not checked against its run's saved test predictions (the "
            "run's data is not available to the API)."
        )
    contributions = result.get("contributions")
    if contributions:
        st.markdown("**What moved this estimate** (SHAP values, log-odds)")
        values = pd.Series(contributions, name="SHAP value").sort_values(key=abs)
        st.bar_chart(values, horizontal=True)
        st.caption(
            "Relative to the average over a sample of training patients: positive values "
            "are associated with higher predicted risk, negative values with lower "
            "predicted risk. They describe the model, not the patient's biology."
        )


def clinical_tab(info: dict[str, Any]) -> None:
    with st.form("clinical_form"):
        values: dict[str, Any] = {}
        for field in info["inputs"]:
            name = field["name"]
            if field["kind"] == "numeric":
                values[name] = st.number_input(name, value=None, key=f"clinical_{name}")
            else:
                choice = st.selectbox(name, [UNKNOWN, *field["categories"]], key=f"clinical_{name}")
                values[name] = None if choice == UNKNOWN else choice
        submitted = st.form_submit_button("Estimate")
    st.caption("Leave a value empty if it is unknown: the model fills it in as in training.")
    for derived, sources in (info.get("derived") or {}).items():
        st.caption(f"`{derived}` is computed from {' and '.join(sources)}, as in training.")
    if submitted:
        try:
            st.session_state["clinical_result"] = client.predict_clinical(values)
        except api.ApiError as exc:
            st.error(str(exc))
    show_result("clinical")


def ct_tab(info: dict[str, Any]) -> None:
    upload = info.get("upload") or {}
    uploaded = st.file_uploader("CT scan", type=SCAN_TYPES)
    st.caption(
        "One scan file (.nii, .nii.gz, .nrrd, .mha) or a .zip of one DICOM series, up to "
        f"{upload.get('max_upload_mb', '?')} MB. Use de-identified research scans only. "
        "The API deletes the file once it is scored."
    )
    if uploaded is not None and st.button("Estimate from scan"):
        with st.spinner("Scoring the scan (lung segmentation can take minutes on a CPU)"):
            try:
                st.session_state["ct_result"] = client.predict_ct(
                    uploaded.name, uploaded.getvalue()
                )
            except api.ApiError as exc:
                st.error(str(exc))
    show_result("ct")


def fusion_tab(info: dict[str, Any]) -> None:
    results = {s: st.session_state.get(f"{s}_result") for s in info["inputs"]}
    missing = [TITLES.get(s, s) for s, r in results.items() if r is None]
    if missing:
        st.info(f"Get the {' and '.join(missing)} estimate first: this model combines them.")
        return
    stale = [s for s, r in results.items() if r["run"] != info["input_runs"][s]]
    if stale:
        st.warning(
            f"The {', '.join(stale)} estimate came from a run this model was not trained on "
            "(the API was restarted with other runs). Estimate it again."
        )
        return
    st.write({TITLES.get(s, s): f"{r['probability']:.1%}" for s, r in results.items()})
    if st.button("Combine"):
        try:
            st.session_state["fusion_result"] = client.predict_fusion(
                {s: r["probability"] for s, r in results.items()}
            )
        except api.ApiError as exc:
            st.error(str(exc))
    show_result("fusion")
    diffs = ((info.get("metrics") or {}).get("auc_difference") or {}).get("test") or {}
    for name, d in diffs.items():
        st.caption(
            f"Test AUC, combined minus {name.removeprefix('fusion_minus_')} alone: "
            f"{d['delta']:+.3f} ({100 * d['ci_level']:.0f}% CI {d['ci_low']:+.3f} to "
            f"{d['ci_high']:+.3f})."
        )


st.set_page_config(page_title="LungRisk (research prototype)", layout="centered")
st.title("Lung cancer risk models")
st.error(DISCLAIMER)

with st.sidebar:
    url = st.text_input("API URL", value=os.environ.get(API_URL_ENV, api.DEFAULT_URL))
    client = api.LungRiskClient(url)
    try:
        models = client.models()["models"]
    except api.ApiError as exc:
        st.error(f"API not reachable: {exc}")
        st.caption("Start it with `make api`.")
        st.stop()
    for stage, title in TITLES.items():
        model = models.get(stage) or {}
        if model.get("available"):
            check = "" if model.get("verified") else " (not verified)"
            st.success(f"{title}: `{model['run']}`{check}")
        else:
            st.warning(f"{title}: unavailable. {model.get('reason') or ''}")
    st.caption(f"lungrisk v{__version__}")

tabs = st.tabs(list(TITLES.values()))
for tab, (stage, show) in zip(
    tabs, (("clinical", clinical_tab), ("ct", ct_tab), ("fusion", fusion_tab)), strict=True
):
    with tab:
        model = models.get(stage) or {}
        if not model.get("available"):
            st.info(f"Not available: {model.get('reason') or 'not configured'}")
            continue
        show(model)
        show_run_metrics(model)
