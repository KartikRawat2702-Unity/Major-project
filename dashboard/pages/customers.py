import pandas as pd
import streamlit as st
import plotly.express as px

from dashboard.dashboard_utils import format_currency, format_number, load_processed_data

st.set_page_config(page_title="Customer Intelligence", page_icon="🤝", layout="wide")

payload = load_processed_data()
rfm_segments = payload["rfm_segments"].copy()
rfm_summary = payload["rfm_summary"].copy()

st.title("Customer Intelligence")
st.caption("Customer segmentation based on the processed RFM outputs.")

st.metric("Eligible Customers", format_number(rfm_segments["CustomerID"].nunique()))

segment_labels = {
    0: "Higher-Value / More Active",
    1: "Lower-Value / Less Active",
}

rfm_summary = rfm_summary.copy()
rfm_summary["segment_label"] = rfm_summary["Cluster"].map(segment_labels)

st.subheader("Segment Sizes")
fig = px.bar(rfm_summary, x="segment_label", y="customers", text="customers", title="Customer Segment Sizes")
fig.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
fig.update_layout(template="plotly_white")
st.plotly_chart(fig, width="stretch")

st.subheader("Segment Revenue Contribution")
fig = px.bar(rfm_summary, x="segment_label", y="pct_customer_revenue", text="pct_customer_revenue", title="Segment Revenue Contribution")
fig.update_traces(texttemplate="%{text:.1f}%%", textposition="outside")
fig.update_layout(template="plotly_white")
st.plotly_chart(fig, width="stretch")

col1, col2, col3 = st.columns(3)
for idx, metric in enumerate(["avg_recency", "avg_frequency", "avg_monetary"]):
    with col1 if idx == 0 else col2 if idx == 1 else col3:
        st.subheader(metric.replace("avg_", "").title())
        figure = px.bar(rfm_summary, x="segment_label", y=metric, text=metric, title=f"{metric.replace('avg_', '').title()} by Segment")
        figure.update_traces(texttemplate="%{text:,.1f}", textposition="outside")
        figure.update_layout(template="plotly_white")
        st.plotly_chart(figure, width="stretch")

st.warning("Frequency is measured as transaction-record frequency because the dataset lacks an order identifier.")
