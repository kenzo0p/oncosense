"""LungRisk Streamlit app: a thin client of the API (``make api``, then ``make app``).

Two tabs: *Patient details* (the clinical model, PLCOm2012 and the top SHAP factors with
the waterfall figure) and *CT scan* (nodule scores with Grad-CAM images, and the
whole-scan model when it is served). When a combined (fusion) model is served, a card
below the tabs combines the two estimates.

A ``notice`` from the API (``serving.notice``, e.g. the synthetic demo of ``make demo``)
is shown on every page and in the sidebar.

All models run in the API; this process only sends requests (``LUNGRISK_API_URL``,
default http://127.0.0.1:8000) and shows the answers, so it never loads torch,
xgboost or shap. Entered values and uploaded scans are not stored here.

Research prototype. Not a medical device; not for clinical use.
"""

from __future__ import annotations

import base64
import os
from typing import Any

import pandas as pd
import streamlit as st

from lungrisk import __version__
from lungrisk.serving import client as api
from lungrisk.serving.common import BANNER, DISCLAIMER

API_URL_ENV = "LUNGRISK_API_URL"
UNKNOWN = "(unknown)"
TITLES = {
    "clinical": "Clinical",
    "ct": "Whole-scan CT",
    "ctnodule": "CT nodules",
    "fusion": "Combined",
}
SCAN_TYPES = ["mhd", "raw", "zraw", "zip", "nii", "gz", "nrrd", "mha"]
CENTRE_COLUMNS = ["x_mm", "y_mm", "z_mm"]


def png(data: str) -> bytes:
    return base64.b64decode(data)


def show_run_metrics(info: dict[str, Any]) -> None:
    """The served run's held-out test evaluation: AUC with CI, Brier, calibration plot."""
    metrics = info.get("metrics") or {}
    test = metrics.get("test") or metrics.get("test_patient")
    if not test:
        st.caption("This run has no saved test-set metrics.")
        return
    st.caption(
        f"Run `{info['run']}` on its {test['n']} held-out test patients: AUC {test['auc']:.3f} "
        f"({100 * test['ci_level']:.0f}% CI {test['auc_ci_low']:.3f}-{test['auc_ci_high']:.3f}), "
        f"Brier score {test['brier']:.3f}."
    )
    with st.expander("Calibration on the test patients"):
        image = client.calibration_plot(info["stage"])
        if image is None:
            st.caption("No calibration plot saved for this run.")
        else:
            st.image(image)


def show_checks(result: dict[str, Any]) -> None:
    for warning in result.get("warnings") or []:
        st.warning(warning)
    if not result.get("verified"):
        st.info(
            "This model was not checked against its run's saved test predictions (the "
            "run's data is not available to the API)."
        )


# --- patient details -----------------------------------------------------------------


def field_input(field: dict[str, Any], *, optional: bool = False) -> Any:
    name = field["name"]
    label = f"{name} (PLCOm2012 only)" if optional else name
    if field["kind"] == "numeric":
        return st.number_input(label, value=None, key=f"clinical_{name}")
    choice = st.selectbox(label, [UNKNOWN, *field["categories"]], key=f"clinical_{name}")
    return None if choice == UNKNOWN else choice


def clinical_card(result: dict[str, Any]) -> None:
    with st.container(border=True):
        st.subheader("Clinical risk")
        model_col, plco_col = st.columns(2)
        model_col.metric("Model predicted risk", f"{result['probability']:.1%}")
        plco = result.get("plcom2012") or {}
        value = plco.get("probability")
        plco_col.metric(
            f"PLCOm2012 ({plco.get('horizon_years', '?')}-year risk)",
            "n/a" if value is None else f"{value:.1%}",
        )
        st.caption(
            "Model risk: the outcome as defined in its training dataset, not a calibrated "
            "risk for any population outside it."
        )
        if plco.get("note"):
            st.caption(f"PLCOm2012: {plco['note']}")
        show_checks(result)
        factors = result.get("top_factors")
        if factors:
            st.markdown("**Top factors** (SHAP values, log-odds)")
            st.markdown(
                "\n".join(f"- {f['text']} ({f['shap']:+.3f})" for f in factors),
            )
        if result.get("waterfall_png"):
            st.image(png(result["waterfall_png"]), caption=result.get("interpretation"))
        elif result.get("interpretation"):
            st.caption(result["interpretation"])


def patient_tab(info: dict[str, Any]) -> None:
    with st.form("clinical_form"):
        values: dict[str, Any] = {}
        for field in info["inputs"]:
            values[field["name"]] = field_input(field)
        for field in info.get("reference_inputs") or []:
            value = field_input(field, optional=True)
            if value is not None:
                values[field["name"]] = value
        submitted = st.form_submit_button("Estimate")
    st.caption("Leave a value empty if it is unknown: the model fills it in as in training.")
    for derived, sources in (info.get("derived") or {}).items():
        st.caption(f"`{derived}` is computed from {' and '.join(sources)}, as in training.")
    if submitted:
        try:
            st.session_state["clinical_result"] = client.predict_clinical(values)
        except api.ApiError as exc:
            st.error(str(exc))
    if st.session_state.get("clinical_result"):
        clinical_card(st.session_state["clinical_result"])
    show_run_metrics(info)


# --- CT scan -------------------------------------------------------------------------


def nodule_card(result: dict[str, Any]) -> None:
    with st.container(border=True):
        st.subheader("CT nodules")
        st.metric(f"Patient score ({result['patient_score']})", f"{result['probability']:.1%}")
        show_checks(result)
        for nodule in result["nodules"]:
            x, y, z = nodule["centre_mm"]
            st.markdown(
                f"**Nodule {nodule['index']}** at ({x:.1f}, {y:.1f}, {z:.1f}) mm: "
                f"predicted malignancy risk {nodule['probability']:.1%}"
            )
            st.image(png(nodule["gradcam_png"]))
        st.caption(result["interpretation"])


def scan_card(result: dict[str, Any]) -> None:
    with st.container(border=True):
        st.subheader("Whole-scan CT model")
        st.metric("Model probability", f"{result['probability']:.1%}")
        show_checks(result)


def ct_tab(nodule_info: dict[str, Any], scan_info: dict[str, Any]) -> None:
    upload = nodule_info.get("upload") or scan_info.get("upload") or {}
    uploaded = st.file_uploader("CT scan", type=SCAN_TYPES, accept_multiple_files=True)
    st.caption(
        "A .mhd header with its .raw data file, a .zip of one DICOM series, or one .nii, "
        f".nii.gz, .nrrd or .mha file, up to {upload.get('max_upload_mb', '?')} MB. Use "
        "de-identified research scans only. The API deletes the files once they are scored."
    )
    files = [(f.name, f.getvalue()) for f in uploaded or []]

    if nodule_info.get("available"):
        st.markdown(
            "**Nodule centres**: world coordinates in mm (x, y, z), as in the LUNA16 / "
            "LUNA25 annotations. This prototype has no nodule detector."
        )
        centres = st.data_editor(
            pd.DataFrame(columns=CENTRE_COLUMNS, dtype=float),
            num_rows="dynamic",
            key="nodule_centres",
        )
        if st.button("Score nodules", disabled=not files):
            rows = centres.dropna()
            if rows.empty:
                st.error("Enter at least one nodule centre (x, y and z).")
            else:
                nodules = [
                    {"x": float(r.x_mm), "y": float(r.y_mm), "z": float(r.z_mm)}
                    for r in rows.itertuples()
                ]
                with st.spinner("Scoring the nodules"):
                    try:
                        st.session_state["ctnodule_result"] = client.predict_ct(files, nodules)
                    except api.ApiError as exc:
                        st.error(str(exc))
        if st.session_state.get("ctnodule_result"):
            nodule_card(st.session_state["ctnodule_result"])
        show_run_metrics(nodule_info)
    else:
        st.info(f"Nodule model not available: {nodule_info.get('reason') or 'not configured'}")

    if scan_info.get("available"):
        if st.button("Score the whole scan", disabled=not files):
            with st.spinner("Scoring the scan (lung segmentation can take minutes on a CPU)"):
                try:
                    st.session_state["ct_result"] = client.predict_ct_scan(files)
                except api.ApiError as exc:
                    st.error(str(exc))
        if st.session_state.get("ct_result"):
            scan_card(st.session_state["ct_result"])
        show_run_metrics(scan_info)


# --- combined ------------------------------------------------------------------------


def combined_card(info: dict[str, Any]) -> None:
    with st.container(border=True):
        st.subheader("Combined estimate")
        results = {s: st.session_state.get(f"{s}_result") for s in info["inputs"]}
        missing = [TITLES.get(s, s) for s, r in results.items() if r is None]
        if missing:
            st.info(f"Get the {' and '.join(missing)} estimate first: this model combines them.")
            return
        stale = [s for s, r in results.items() if r["run"] != info["input_runs"][s]]
        if stale:
            st.warning(
                f"The {', '.join(stale)} estimate came from a run this model was not trained "
                "on (the API was restarted with other runs). Estimate it again."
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
        result = st.session_state.get("fusion_result")
        if result:
            st.metric("Combined probability", f"{result['probability']:.1%}")
            show_checks(result)
        diffs = ((info.get("metrics") or {}).get("auc_difference") or {}).get("test") or {}
        for name, d in diffs.items():
            st.caption(
                f"Test AUC, combined minus {name.removeprefix('fusion_minus_')} alone: "
                f"{d['delta']:+.3f} ({100 * d['ci_level']:.0f}% CI {d['ci_low']:+.3f} to "
                f"{d['ci_high']:+.3f})."
            )
        show_run_metrics(info)


st.set_page_config(page_title="LungRisk (research prototype)", layout="centered")
st.title("Lung cancer risk models")
st.error(BANNER)
st.caption(DISCLAIMER)

with st.sidebar:
    url = st.text_input("API URL", value=os.environ.get(API_URL_ENV, api.DEFAULT_URL))
    client = api.LungRiskClient(url)
    try:
        listing = client.models()
    except api.ApiError as exc:
        st.error(f"API not reachable: {exc}")
        st.caption("Start it with `make api`.")
        st.stop()
    models = listing["models"]
    notice = listing.get("notice")
    if notice:
        st.warning(notice)
    for stage, title in TITLES.items():
        model = models.get(stage) or {}
        if model.get("available"):
            check = "" if model.get("verified") else " (not verified)"
            st.success(f"{title}: `{model['run']}`{check}")
        else:
            st.warning(f"{title}: unavailable. {model.get('reason') or ''}")
    st.caption(f"lungrisk v{__version__}")

if notice:  # e.g. the synthetic demo (serving.notice): on every page, above the results
    st.warning(notice)

patient, ct = st.tabs(["Patient details", "CT scan"])
with patient:
    clinical = models.get("clinical") or {}
    if clinical.get("available"):
        patient_tab(clinical)
    else:
        st.info(f"Not available: {clinical.get('reason') or 'not configured'}")
with ct:
    ct_tab(models.get("ctnodule") or {}, models.get("ct") or {})

fusion = models.get("fusion") or {}
if fusion.get("available"):
    combined_card(fusion)
