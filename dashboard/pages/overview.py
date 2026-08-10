import pandas as pd
import streamlit as st
import plotly.express as px

from dashboard.dashboard_utils import format_currency, format_number, load_processed_data

st.set_page_config(page_title="Executive Overview", page_icon="📈", layout="wide")

payload = load_processed_data()
kpi = payload["kpi"].copy()
monthly_sales = payload["monthly_sales"].copy()
transaction_summary = payload["transaction_summary"].copy()

st.title("Executive Overview")
st.caption("Portfolio-quality view of the processed KPI, sales, and forecasting outputs.")

metric_map = {
    "Valid Sales Revenue": "Valid Sales Revenue",
    "Gross Revenue": "Gross Revenue",
    "Valid Sales Transactions": "Valid Sales Transactions",
    "Unique Customers": "Unique Customers",
    "Total Quantity Sold": "Total Quantity Sold",
    "Average Revenue per Transaction Record": "Average Revenue per Transaction Record",
}

cols = st.columns(3)
for idx, (label, metric) in enumerate(metric_map.items()):
    row = kpi[kpi["metric"] == metric].iloc[0]
    with cols[idx % 3]:
        st.metric(label=label, value=format_currency(row["value"]) if row["unit"] == "currency" else format_number(row["value"]))

st.subheader("Monthly Revenue Trend")
fig = px.line(monthly_sales, x="month", y="revenue", markers=True, title="Monthly Revenue")
fig.update_layout(template="plotly_white")
st.plotly_chart(fig, width="stretch")

st.subheader("Gross vs Valid Sales Revenue")
comparison = pd.DataFrame(
    {
        "Category": ["Gross Revenue", "Valid Sales Revenue"],
        "Revenue": [kpi.loc[kpi["metric"] == "Gross Revenue", "value"].iloc[0], kpi.loc[kpi["metric"] == "Valid Sales Revenue", "value"].iloc[0]],
    }
)
fig = px.bar(comparison, x="Category", y="Revenue", text="Revenue", title="Gross vs Valid Sales Revenue")
fig.update_traces(texttemplate="$%{text:,.0f}", textposition="outside")
fig.update_layout(template="plotly_white")
st.plotly_chart(fig, width="stretch")

st.subheader("Transaction Categories")
fig = px.bar(transaction_summary, x="category", y="revenue", text="revenue", title="Revenue by Transaction Category")
fig.update_traces(texttemplate="$%{text:,.0f}", textposition="outside")
fig.update_layout(template="plotly_white")
st.plotly_chart(fig, width="stretch")
