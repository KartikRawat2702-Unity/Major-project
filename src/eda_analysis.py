from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DATA_PATH = ROOT / "data" / "processed" / "online_retail_cleaned.csv"
KPI_SUMMARY_PATH = ROOT / "data" / "processed" / "kpi_summary.csv"
MONTHLY_SUMMARY_PATH = ROOT / "data" / "processed" / "monthly_sales.csv"
PRODUCT_SUMMARY_PATH = ROOT / "data" / "processed" / "product_summary.csv"
COUNTRY_SUMMARY_PATH = ROOT / "data" / "processed" / "country_summary.csv"
TRANSACTION_SUMMARY_PATH = ROOT / "data" / "processed" / "transaction_summary.csv"
PLOT_DIR = ROOT / "reports" / "eda_plots"


def load_cleaned_data(path: str | Path | None = None) -> pd.DataFrame:
    data_path = Path(path) if path is not None else PROCESSED_DATA_PATH
    if not data_path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {data_path}")

    df = pd.read_csv(data_path)
    if "InvoiceDate" in df.columns:
        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    return df


def calculate_kpis(df: pd.DataFrame) -> pd.DataFrame:
    gross_revenue = float(df["Revenue"].sum())
    valid_sales_revenue = float(df.loc[df["valid_sales_revenue_record"], "Revenue"].sum())
    gross_transactions = int(len(df))
    valid_sales_transactions = int(df["valid_sales_revenue_record"].sum())
    unique_customers = int(df.loc[df["valid_customer_level_record"], "CustomerID"].dropna().nunique())
    total_quantity_sold = int(df.loc[(df["valid_sales_revenue_record"]) & (df["Quantity"] > 0), "Quantity"].sum())
    avg_revenue_per_transaction_record = float(valid_sales_revenue / valid_sales_transactions) if valid_sales_transactions else 0.0

    kpi_rows = [
        {
            "metric": "Gross Revenue",
            "value": round(gross_revenue, 2),
            "unit": "currency",
            "definition": "Sum of Revenue across all rows in the cleaned dataset, including negative quantities and non-positive prices.",
        },
        {
            "metric": "Valid Sales Revenue",
            "value": round(valid_sales_revenue, 2),
            "unit": "currency",
            "definition": "Sum of Revenue for rows flagged as valid_sales_revenue_record (positive quantity, positive unit price, and non-missing description).",
        },
        {
            "metric": "Gross Transactions",
            "value": gross_transactions,
            "unit": "count",
            "definition": "Count of rows in the cleaned dataset. This is a row-level transaction-record count because the dataset lacks an order identifier.",
        },
        {
            "metric": "Valid Sales Transactions",
            "value": valid_sales_transactions,
            "unit": "count",
            "definition": "Count of rows flagged as valid_sales_revenue_record.",
        },
        {
            "metric": "Unique Customers",
            "value": unique_customers,
            "unit": "count",
            "definition": "Count of distinct CustomerID values among rows flagged as valid_customer_level_record, excluding missing CustomerID values.",
        },
        {
            "metric": "Total Quantity Sold",
            "value": total_quantity_sold,
            "unit": "units",
            "definition": "Sum of positive quantities for rows flagged as valid_sales_revenue_record.",
        },
        {
            "metric": "Average Revenue per Transaction Record",
            "value": round(avg_revenue_per_transaction_record, 2),
            "unit": "currency",
            "definition": "Valid sales revenue divided by valid sales transaction records; this is a row-level proxy and not a true order-level average order value.",
        },
    ]

    kpi_df = pd.DataFrame(kpi_rows)
    return kpi_df


def build_reconciliation_table(df: pd.DataFrame) -> pd.DataFrame:
    gross_population = df
    valid_sales_population = df.loc[df["valid_sales_revenue_record"]]
    valid_customer_population = df.loc[df["valid_customer_level_record"]]
    positive_quantity_population = df.loc[(df["valid_sales_revenue_record"]) & (df["Quantity"] > 0)]

    reconciliation_rows = [
        {
            "metric": "Gross Revenue",
            "definition": "Sum of Revenue across all cleaned rows.",
            "value": round(float(gross_population["Revenue"].sum()), 2),
            "included_rows": "All cleaned rows",
            "excluded_rows": "None",
        },
        {
            "metric": "Valid Sales Revenue",
            "definition": "Sum of Revenue for rows flagged as valid_sales_revenue_record.",
            "value": round(float(valid_sales_population["Revenue"].sum()), 2),
            "included_rows": "Rows where valid_sales_revenue_record = True",
            "excluded_rows": "Rows where valid_sales_revenue_record = False",
        },
        {
            "metric": "Gross Transactions",
            "definition": "Count of all cleaned rows.",
            "value": int(len(gross_population)),
            "included_rows": "All cleaned rows",
            "excluded_rows": "None",
        },
        {
            "metric": "Valid Sales Transactions",
            "definition": "Count of rows flagged as valid_sales_revenue_record.",
            "value": int(len(valid_sales_population)),
            "included_rows": "Rows where valid_sales_revenue_record = True",
            "excluded_rows": "Rows where valid_sales_revenue_record = False",
        },
        {
            "metric": "Unique Customers",
            "definition": "Distinct CustomerID values among rows flagged as valid_customer_level_record and with non-missing CustomerID.",
            "value": int(valid_customer_population["CustomerID"].dropna().nunique()),
            "included_rows": "Rows where valid_customer_level_record = True",
            "excluded_rows": "Rows with missing CustomerID or invalid sales criteria",
        },
        {
            "metric": "Total Quantity Sold",
            "definition": "Sum of positive quantities among rows flagged as valid_sales_revenue_record.",
            "value": int(positive_quantity_population["Quantity"].sum()),
            "included_rows": "Rows where valid_sales_revenue_record = True and Quantity > 0",
            "excluded_rows": "Rows with non-positive quantity or invalid sales criteria",
        },
        {
            "metric": "Average Revenue per Transaction Record",
            "definition": "Valid sales revenue divided by valid sales transaction records; a row-level proxy, not a true order-level average order value.",
            "value": round(float(valid_sales_population["Revenue"].sum() / len(valid_sales_population)), 2) if len(valid_sales_population) else 0.0,
            "included_rows": "Rows where valid_sales_revenue_record = True",
            "excluded_rows": "Rows where valid_sales_revenue_record = False",
        },
    ]

    return pd.DataFrame(reconciliation_rows)


def calculate_time_series(df: pd.DataFrame) -> pd.DataFrame:
    valid_sales = df.loc[df["valid_sales_revenue_record"]].copy()
    valid_sales = valid_sales.dropna(subset=["InvoiceDate"]).copy()

    daily = (
        valid_sales.assign(date=valid_sales["InvoiceDate"].dt.normalize())
        .groupby("date", as_index=False)
        .agg(
            revenue=("Revenue", "sum"),
            transactions=("Revenue", "size"),
            quantity=("Quantity", "sum"),
        )
    )

    monthly = (
        valid_sales.assign(month=valid_sales["InvoiceDate"].dt.to_period("M"))
        .groupby("month", as_index=False)
        .agg(
            revenue=("Revenue", "sum"),
            transactions=("Revenue", "size"),
            quantity=("Quantity", "sum"),
        )
    )
    monthly["month"] = monthly["month"].astype(str)
    monthly["revenue_growth_pct"] = monthly["revenue"].pct_change() * 100

    yearly = (
        valid_sales.assign(year=valid_sales["InvoiceDate"].dt.year)
        .groupby("year", as_index=False)
        .agg(revenue=("Revenue", "sum"), transactions=("Revenue", "size"))
    )

    monthly["month_number"] = monthly["month"].str[-2:].astype(int)
    monthly["month_name"] = pd.to_datetime(monthly["month_number"], format="%m").dt.strftime("%b")
    monthly["year"] = monthly["month"].str[:4].astype(int)

    time_series = {
        "daily": daily,
        "monthly": monthly,
        "yearly": yearly,
    }
    return time_series


def calculate_product_summary(df: pd.DataFrame) -> pd.DataFrame:
    valid_sales = df.loc[df["valid_sales_revenue_record"]].copy()
    valid_sales["product_label"] = valid_sales["Description"].fillna("Missing Description")
    valid_sales["product_label"] = valid_sales["product_label"].astype(str).str.strip()
    valid_sales.loc[valid_sales["product_label"] == "", "product_label"] = "Missing Description"

    product_summary = (
        valid_sales.groupby("product_label", as_index=False)
        .agg(
            revenue=("Revenue", "sum"),
            quantity=("Quantity", "sum"),
            transactions=("Revenue", "size"),
        )
        .assign(revenue_per_transaction=lambda x: x["revenue"] / x["transactions"])
        .sort_values(["revenue", "transactions"], ascending=[False, False])
        .reset_index(drop=True)
    )
    return product_summary


def calculate_country_summary(df: pd.DataFrame) -> pd.DataFrame:
    valid_sales = df.loc[df["valid_sales_revenue_record"]].copy()
    country_summary = (
        valid_sales.groupby("Country", as_index=False)
        .agg(
            revenue=("Revenue", "sum"),
            quantity=("Quantity", "sum"),
            transactions=("Revenue", "size"),
            customers=("CustomerID", lambda s: s.dropna().nunique()),
        )
        .sort_values("revenue", ascending=False)
        .reset_index(drop=True)
    )
    return country_summary


def calculate_transaction_characteristics(df: pd.DataFrame) -> pd.DataFrame:
    gross_revenue = round(float((df["Quantity"] * df["UnitPrice"]).sum()), 2)
    valid_sales_revenue = round(float(df.loc[df["valid_sales_revenue_record"], "Revenue"].sum()), 2)
    negative_quantity_revenue = round(float(df.loc[df["negative_quantity"], "Revenue"].sum()), 2)
    non_positive_price_revenue = round(float(df.loc[df["non_positive_unit_price"], "Revenue"].sum()), 2)
    missing_customer_revenue = round(float(df.loc[df["missing_customer_id"], "Revenue"].sum()), 2)

    summary = pd.DataFrame(
        [
            {
                "category": "Gross Activity",
                "rows": int(len(df)),
                "revenue": gross_revenue,
                "quantity": int(df["Quantity"].sum()),
            },
            {
                "category": "Valid Sales Revenue",
                "rows": int(df["valid_sales_revenue_record"].sum()),
                "revenue": valid_sales_revenue,
                "quantity": int(df.loc[df["valid_sales_revenue_record"], "Quantity"].sum()),
            },
            {
                "category": "Negative Quantity Records",
                "rows": int(df["negative_quantity"].sum()),
                "revenue": negative_quantity_revenue,
                "quantity": int(df.loc[df["negative_quantity"], "Quantity"].sum()),
            },
            {
                "category": "Non-Positive Price Records",
                "rows": int(df["non_positive_unit_price"].sum()),
                "revenue": non_positive_price_revenue,
                "quantity": int(df.loc[df["non_positive_unit_price"], "Quantity"].sum()),
            },
            {
                "category": "Missing CustomerID Records",
                "rows": int(df["missing_customer_id"].sum()),
                "revenue": missing_customer_revenue,
                "quantity": int(df.loc[df["missing_customer_id"], "Quantity"].sum()),
            },
        ]
    )
    return summary


def create_visualizations(df: pd.DataFrame, output_dir: str | Path | None = None) -> list[Path]:
    output_dir = Path(output_dir) if output_dir is not None else PLOT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    valid_sales = df.loc[df["valid_sales_revenue_record"]].copy()
    valid_sales = valid_sales.dropna(subset=["InvoiceDate"]).copy()

    monthly = (
        valid_sales.assign(month=valid_sales["InvoiceDate"].dt.to_period("M"))
        .groupby("month", as_index=False)
        .agg(revenue=("Revenue", "sum"), transactions=("Revenue", "size"))
    )
    monthly["month"] = monthly["month"].astype(str)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(monthly["month"], monthly["revenue"], marker="o", linewidth=2, color="#1f77b4")
    ax.set_title("Monthly Valid Sales Revenue")
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    monthly_path = output_dir / "monthly_revenue.png"
    fig.savefig(monthly_path, dpi=200)
    plt.close(fig)

    product_summary = calculate_product_summary(df).head(10)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=product_summary, x="revenue", y="product_label", palette="viridis", ax=ax)
    ax.set_title("Top Products by Valid Sales Revenue")
    ax.set_xlabel("Revenue")
    ax.set_ylabel("Product")
    fig.tight_layout()
    product_path = output_dir / "top_products_revenue.png"
    fig.savefig(product_path, dpi=200)
    plt.close(fig)

    country_summary = calculate_country_summary(df).head(10)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=country_summary, x="revenue", y="Country", palette="mako", ax=ax)
    ax.set_title("Top Countries by Valid Sales Revenue")
    ax.set_xlabel("Revenue")
    ax.set_ylabel("Country")
    fig.tight_layout()
    country_path = output_dir / "top_countries_revenue.png"
    fig.savefig(country_path, dpi=200)
    plt.close(fig)

    transaction_summary = calculate_transaction_characteristics(df)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=transaction_summary, x="category", y="revenue", palette="Set2", ax=ax)
    ax.set_title("Revenue by Transaction Category")
    ax.set_xlabel("Category")
    ax.set_ylabel("Revenue")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    transaction_path = output_dir / "transaction_revenue_mix.png"
    fig.savefig(transaction_path, dpi=200)
    plt.close(fig)

    return [monthly_path, product_path, country_path, transaction_path]


def run_eda(output_dir: str | Path | None = None) -> dict[str, Any]:
    df = load_cleaned_data()
    kpi_df = calculate_kpis(df)
    reconciliation_df = build_reconciliation_table(df)
    time_series = calculate_time_series(df)
    product_summary = calculate_product_summary(df)
    country_summary = calculate_country_summary(df)
    transaction_summary = calculate_transaction_characteristics(df)

    kpi_df.to_csv(KPI_SUMMARY_PATH, index=False)
    reconciliation_df.to_csv(ROOT / "data" / "processed" / "kpi_reconciliation.csv", index=False)
    time_series["monthly"].to_csv(MONTHLY_SUMMARY_PATH, index=False)
    product_summary.to_csv(PRODUCT_SUMMARY_PATH, index=False)
    country_summary.to_csv(COUNTRY_SUMMARY_PATH, index=False)
    transaction_summary.to_csv(TRANSACTION_SUMMARY_PATH, index=False)

    plot_paths = create_visualizations(df, output_dir=output_dir)

    maybe_top_month = time_series["monthly"].sort_values("revenue", ascending=False).head(1)
    maybe_top_product = product_summary.head(1)
    maybe_top_country = country_summary.head(1)

    insights = {
        "top_month": maybe_top_month.to_dict(orient="records"),
        "top_product": maybe_top_product.to_dict(orient="records"),
        "top_country": maybe_top_country.to_dict(orient="records"),
    }

    return {
        "kpi_summary": kpi_df,
        "reconciliation_table": reconciliation_df,
        "time_series": time_series,
        "product_summary": product_summary,
        "country_summary": country_summary,
        "transaction_summary": transaction_summary,
        "plot_paths": plot_paths,
        "insights": insights,
    }


if __name__ == "__main__":
    output = run_eda()
    print("KPI Summary")
    print(output["kpi_summary"].to_string(index=False))
    print("\nMonthly Summary")
    print(output["time_series"]["monthly"].head().to_string(index=False))
    print(f"\nSaved KPI summary to: {KPI_SUMMARY_PATH}")
