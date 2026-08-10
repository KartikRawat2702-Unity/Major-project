# Ternovate Data Science Major Project

## Business Sales Analytics & Customer Intelligence Dashboard

This repository contains an end-to-end data science workflow for the UCI Online Retail dataset. The project covers data cleaning, KPI development, customer segmentation, sales forecasting, and a Streamlit dashboard. The implementation is organized around a clearly defined valid-sales rule and uses outputs generated from the cleaned dataset.

## What the project includes

- Data download and ingestion via [src/download_data.py](src/download_data.py)
- Data cleaning and validity flagging in [src/preprocessing.py](src/preprocessing.py)
- KPI calculation and reconciliation in [src/eda_analysis.py](src/eda_analysis.py)
- Customer segmentation using RFM features and clustering in [src/customer_segmentation.py](src/customer_segmentation.py)
- Monthly revenue forecasting in [src/forecasting.py](src/forecasting.py)
- An interactive dashboard in [dashboard/app.py](dashboard/app.py) with separate pages for overview, sales, customers, forecasting, insights, and methodology

## Dataset

- Source: UCI Machine Learning Repository, Online Retail dataset
- Raw file: [data/raw/online_retail.csv](data/raw/online_retail.csv)
- The source data contains transactional records from a UK-based online retailer covering the period from 2010-12-01 to 2011-12-09
- The raw file includes 541,909 rows and 6 columns
- The dataset does not include a true order identifier, so transaction metrics are reported as row-level proxies rather than order-level averages

## Verified outputs

The processed outputs in [data/processed](data/processed) were generated from the cleaned dataset and are used by the dashboard.

- Gross Revenue: 9,720,132.69
- Valid Sales Revenue: 10,636,228.14
- Gross Transactions: 535,902
- Valid Sales Transactions: 524,231
- Unique Customers: 4,338
- Total Quantity Sold: 5,570,902
- Average Revenue per Transaction Record: 20.29

Customer segmentation selected 2 clusters:
- Cluster 0: 1,896 customers, 86.84% of customer revenue
- Cluster 1: 2,442 customers, 13.16% of customer revenue

Forecasting compared several baseline models and selected the naive previous-month approach based on the lowest MAE and RMSE on a 3-month holdout set:
- MAE: 320,325.68
- RMSE: 357,980.33

## Project structure

```text
Ternovate_Data_Science_Major_Project/
├── dashboard/
├── data/
│   ├── processed/
│   └── raw/
├── models/
├── notebooks/
├── reports/
└── src/
```

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate

pip install -r requirements.txt
python src/download_data.py
```

## Run the workflow

- Exploratory analysis and preprocessing notebook: [notebooks/01_data_cleaning_and_eda.ipynb](notebooks/01_data_cleaning_and_eda.ipynb)
- Customer segmentation notebook: [notebooks/02_customer_segmentation.ipynb](notebooks/02_customer_segmentation.ipynb)
- Forecasting notebook: [notebooks/03_sales_forecasting.ipynb](notebooks/03_sales_forecasting.ipynb)

Run the dashboard locally with:

```bash
streamlit run dashboard/app.py
```

## Notes and methodology

- The valid-sales definition is based on the preprocessing pipeline and is used consistently across KPI, segmentation, and forecasting analysis.
- The dashboard uses the processed CSV files in [data/processed](data/processed) so the app remains consistent with the analytical outputs.
- Forecasting is intentionally presented as a baseline extrapolation rather than a guaranteed business outcome.

