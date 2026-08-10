import pandas as pd
import streamlit as st
import plotly.express as px

from dashboard.dashboard_utils import format_currency, format_number, load_processed_data

st.set_page_config(page_title="Sales Analytics", page_icon="🛒", layout="wide")

payload = load_processed_data()
monthly_sales = payload["monthly_sales"].copy()
product_summary = payload["product_summary"].copy()
country_summary = payload["country_summary"].copy()

st.title("Sales Analytics")
st.caption("Interactive views of sales activity using the processed analytical outputs.")

with st.sidebar:
    st.header("Filters")
    selected_year = st.selectbox("Year", options=sorted(monthly_sales["year"].dropna().unique().tolist()))
    monthly_filtered = monthly_sales[monthly_sales["year"] == selected_year]

st.subheader("Monthly Revenue")
fig = px.line(monthly_filtered, x="month", y="revenue", markers=True, title=f"Monthly Revenue for {selected_year}")
fig.update_layout(template="plotly_white")
st.plotly_chart(fig, width="stretch")

col1, col2 = st.columns(2)
with col1:
    st.subheader("Top Products by Revenue")
    top_products_revenue = product_summary.head(10)
    fig = px.bar(top_products_revenue, x="product_label", y="revenue", text="revenue", title="Top Products by Revenue")
    fig.update_traces(texttemplate="$%{text:,.0f}", textposition="outside")
    fig.update_layout(template="plotly_white", xaxis_tickangle=-30)
    st.plotly_chart(fig, width="stretch")

with col2:
    st.subheader("Top Products by Quantity")
    top_products_qty = product_summary.sort_values("quantity", ascending=False).head(10)
    fig = px.bar(top_products_qty, x="product_label", y="quantity", text="quantity", title="Top Products by Quantity")
    fig.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
    fig.update_layout(template="plotly_white", xaxis_tickangle=-30)
    st.plotly_chart(fig, width="stretch")

col3, col4 = st.columns(2)
with col3:
    st.subheader("Country Revenue")
    fig = px.bar(country_summary.head(10), x="Country", y="revenue", text="revenue", title="Top Countries by Revenue")
    fig.update_traces(texttemplate="$%{text:,.0f}", textposition="outside")
    fig.update_layout(template="plotly_white", xaxis_tickangle=-30)
    st.plotly_chart(fig, width="stretch")

with col4:
    st.subheader("Country Quantity")
    fig = px.bar(country_summary.sort_values("quantity", ascending=False).head(10), x="Country", y="quantity", text="quantity", title="Top Countries by Quantity")
    fig.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
    fig.update_layout(template="plotly_white", xaxis_tickangle=-30)
    st.plotly_chart(fig, width="stretch")
