import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
from dashboard.dashboard_utils import load_processed_data

st.set_page_config(
    page_title="Business Sales Analytics",
    page_icon="📊",
    layout="wide",
)

st.title("Business Sales Analytics & Customer Intelligence")
st.caption("An end-to-end dashboard using the cleaned dataset, KPI outputs, segmentation results, and forecasting models.")

payload = load_processed_data()
kpi = payload["kpi"].copy()

st.subheader("Dashboard Pages")
st.write("- Executive Overview")
st.write("- Sales Analytics")
st.write("- Customer Intelligence")
st.write("- Forecasting")
st.write("- Business Insights")
st.write("- Data & Methodology")

st.subheader("Current KPI Snapshot")
st.dataframe(kpi[["metric", "value", "unit"]], width="stretch")
