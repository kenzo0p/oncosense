"""LungRisk Streamlit demo. Run with ``make app``.

Research prototype. Not a medical device; not for clinical use.
"""

from __future__ import annotations

import streamlit as st

from lungrisk import __version__
from lungrisk.clinical.transforms import pack_years

st.set_page_config(page_title="LungRisk", layout="centered")
st.title("Lung Cancer Risk Assessment")
st.caption(f"lungrisk v{__version__}")
st.warning("Research prototype for an academic project. Not for clinical use.")

clinical_tab, ct_tab = st.tabs(["Clinical (Stage 1)", "CT (Stage 2)"])

with clinical_tab:
    age = st.number_input("Age (years)", min_value=0, max_value=120, value=60)
    cpd = st.number_input("Cigarettes per day", min_value=0.0, value=0.0, step=1.0)
    years = st.number_input("Years smoked", min_value=0.0, value=0.0, step=1.0)
    st.metric("Pack-years", f"{pack_years(cpd, years):.1f}")
    st.info("No trained clinical model is loaded yet.")

with ct_tab:
    st.info("CT model (Stage 2) not implemented yet.")
