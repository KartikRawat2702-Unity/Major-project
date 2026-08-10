from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = ROOT / "data" / "raw" / "online_retail.csv"
PROCESSED_DATA_PATH = ROOT / "data" / "processed" / "online_retail_cleaned.csv"


def load_transactions(path: str | Path | None = None) -> pd.DataFrame:
    data_path = Path(path) if path is not None else RAW_DATA_PATH
    if not data_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {data_path}")

    df = pd.read_csv(data_path)
    return df


def preprocess_transactions(
    df: pd.DataFrame,
    remove_exact_duplicates: bool = True,
    output_path: str | Path | None = None,
    save_output: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    cleaned = df.copy()

    cleaned["Description"] = cleaned["Description"].astype("string")
    cleaned["Country"] = cleaned["Country"].astype("string")
    cleaned["Quantity"] = pd.to_numeric(cleaned["Quantity"], errors="coerce")
    cleaned["UnitPrice"] = pd.to_numeric(cleaned["UnitPrice"], errors="coerce")
    cleaned["CustomerID"] = pd.to_numeric(cleaned["CustomerID"], errors="coerce").astype("Int64")
    cleaned["InvoiceDate"] = pd.to_datetime(
        cleaned["InvoiceDate"],
        format="%m/%d/%Y %H:%M",
        errors="coerce",
    )

    cleaned["Revenue"] = cleaned["Quantity"] * cleaned["UnitPrice"]
    cleaned["missing_description"] = cleaned["Description"].isna() | cleaned["Description"].astype(str).str.strip().eq("")
    cleaned["missing_customer_id"] = cleaned["CustomerID"].isna()
    cleaned["negative_quantity"] = cleaned["Quantity"] < 0
    cleaned["non_positive_unit_price"] = cleaned["UnitPrice"] <= 0
    cleaned["invalid_invoice_date"] = cleaned["InvoiceDate"].isna()
    cleaned["exact_duplicate"] = cleaned.duplicated(keep="first")

    cleaned["valid_sales_revenue_record"] = (
        cleaned["Quantity"].gt(0)
        & cleaned["UnitPrice"].gt(0)
        & (~cleaned["missing_description"])
    )
    cleaned["valid_customer_level_record"] = (
        cleaned["valid_sales_revenue_record"] & (~cleaned["missing_customer_id"])
    )

    cleaned["analysis_category"] = np.select(
        [
            cleaned["valid_customer_level_record"],
            cleaned["valid_sales_revenue_record"],
            cleaned["missing_customer_id"],
            cleaned["negative_quantity"] | cleaned["non_positive_unit_price"],
        ],
        [
            "customer_level_analysis_ready",
            "sales_revenue_analysis_only",
            "retained_for_non_customer_analysis",
            "retained_for_non_standard_analysis",
        ],
        default="retained_for_other_analysis",
    )

    if remove_exact_duplicates:
        cleaned = cleaned.loc[~cleaned["exact_duplicate"]].reset_index(drop=True)

    summary = {
        "original_row_count": int(len(df)),
        "final_row_count": int(len(cleaned)),
        "rows_removed": int(len(df) - len(cleaned)),
        "rows_removed_reason": "Exact duplicate rows removed after confirming identical values across the full row.",
        "duplicate_rows_removed": int(cleaned["exact_duplicate"].sum()) if "exact_duplicate" in cleaned.columns else 0,
        "duplicate_rows_in_original": int(df.duplicated().sum()),
        "negative_quantity_rows": int((df["Quantity"] < 0).sum()),
        "negative_quantity_revenue": round(float((df.loc[df["Quantity"] < 0, "Quantity"] * df.loc[df["Quantity"] < 0, "UnitPrice"]).sum()), 2),
        "non_positive_unit_price_rows": int((df["UnitPrice"] <= 0).sum()),
        "non_positive_unit_price_revenue": round(float((df.loc[df["UnitPrice"] <= 0, "Quantity"] * df.loc[df["UnitPrice"] <= 0, "UnitPrice"]).sum()), 2),
        "zero_price_rows": int((df["UnitPrice"] == 0).sum()),
        "negative_price_rows": int((df["UnitPrice"] < 0).sum()),
        "missing_customer_id_rows": int(df["CustomerID"].isna().sum()),
        "missing_customer_id_revenue": round(float((df.loc[df["CustomerID"].isna(), "Quantity"] * df.loc[df["CustomerID"].isna(), "UnitPrice"]).sum()), 2),
        "missing_description_rows": int(df["Description"].isna().sum()),
        "missing_description_revenue": round(float((df.loc[df["Description"].isna(), "Quantity"] * df.loc[df["Description"].isna(), "UnitPrice"]).sum()), 2),
        "invalid_invoice_date_rows": int(df["InvoiceDate"].isna().sum()),
        "valid_sales_revenue_record_rows": int(cleaned["valid_sales_revenue_record"].sum()),
        "valid_customer_level_record_rows": int(cleaned["valid_customer_level_record"].sum()),
        "final_columns": list(cleaned.columns),
    }

    if save_output:
        target_path = Path(output_path) if output_path is not None else PROCESSED_DATA_PATH
        target_path.parent.mkdir(parents=True, exist_ok=True)
        cleaned.to_csv(target_path, index=False)
        summary["output_file"] = str(target_path)

    return cleaned, summary


def run_preprocessing(output_path: str | Path | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw_df = load_transactions()
    cleaned_df, summary = preprocess_transactions(
        raw_df,
        remove_exact_duplicates=True,
        output_path=output_path,
        save_output=True,
    )
    return cleaned_df, summary


if __name__ == "__main__":
    cleaned_df, summary = run_preprocessing()
    print(json.dumps(summary, indent=2))
    print(f"Saved cleaned data to: {summary['output_file']}")
