from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"


@st.cache_data(show_spinner=False)
def load_processed_data() -> dict[str, Any]:
    data = pd.read_csv(DATA_DIR / "online_retail_cleaned.csv")
    if "InvoiceDate" in data.columns:
        data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"], errors="coerce")

    kpi = pd.read_csv(DATA_DIR / "kpi_summary.csv")
    monthly_sales = pd.read_csv(DATA_DIR / "monthly_sales.csv")
    product_summary = pd.read_csv(DATA_DIR / "product_summary.csv")
    country_summary = pd.read_csv(DATA_DIR / "country_summary.csv")
    transaction_summary = pd.read_csv(DATA_DIR / "transaction_summary.csv")
    rfm_segments = pd.read_csv(DATA_DIR / "rfm_customer_segments.csv")
    rfm_summary = pd.read_csv(DATA_DIR / "rfm_segment_summary.csv")
    forecast_metrics = pd.read_csv(DATA_DIR / "forecast_metrics.csv")
    monthly_forecast = pd.read_csv(DATA_DIR / "monthly_forecast.csv")

    return {
        "data": data,
        "kpi": kpi,
        "monthly_sales": monthly_sales,
        "product_summary": product_summary,
        "country_summary": country_summary,
        "transaction_summary": transaction_summary,
        "rfm_segments": rfm_segments,
        "rfm_summary": rfm_summary,
        "forecast_metrics": forecast_metrics,
        "monthly_forecast": monthly_forecast,
    }


def format_currency(value: float | int) -> str:
    return f"${value:,.2f}"


def format_number(value: float | int) -> str:
    return f"{value:,.0f}"
