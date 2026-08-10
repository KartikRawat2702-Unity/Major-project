import streamlit as st
import pandas as pd

from dashboard.dashboard_utils import format_currency, format_number, load_processed_data

st.set_page_config(page_title="Business Insights", page_icon="💡", layout="wide")

payload = load_processed_data()
monthly_sales = payload["monthly_sales"].copy()
product_summary = payload["product_summary"].copy()
country_summary = payload["country_summary"].copy()
rfm_summary = payload["rfm_summary"].copy()
kpi = payload["kpi"].copy()

st.title("Business Insights")
st.caption("Evidence-based observations from the processed data and analytical outputs.")

valid_sales_revenue = float(kpi.loc[kpi["metric"] == "Valid Sales Revenue", "value"].iloc[0])
max_month = monthly_sales.loc[monthly_sales["revenue"].idxmax(), "month"]
max_month_revenue = float(monthly_sales.loc[monthly_sales["revenue"].idxmax(), "revenue"])

st.subheader("Observed patterns")
insights = []
insights.append(f"- Valid sales revenue totals {format_currency(valid_sales_revenue)} across the cleaned dataset.")
insights.append(f"- The highest-revenue month is {max_month}, with {format_currency(max_month_revenue)} in revenue.")
insights.append(f"- The top product by revenue is {product_summary.iloc[0]['product_label']} with {format_currency(product_summary.iloc[0]['revenue'])}.")
insights.append(f"- The top country by revenue is {country_summary.iloc[0]['Country']} with {format_currency(country_summary.iloc[0]['revenue'])}.")
insights.append(f"- The higher-value / more active segment represents {rfm_summary.loc[rfm_summary['Cluster'] == 0, 'pct_customer_revenue'].iloc[0]:.1f}% of customer revenue.")
insights.append("- The forecast is limited by the small number of monthly observations and should be treated as a simple analytical extrapolation.")
st.write("\n".join(insights))
