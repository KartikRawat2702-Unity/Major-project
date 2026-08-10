import streamlit as st

st.set_page_config(page_title="Data & Methodology", page_icon="🧭", layout="wide")

st.title("Data & Methodology")
st.caption("Documentation of the data sources, definitions, and analytical methods used in this dashboard.")

st.subheader("Dataset")
st.write("This dashboard uses the UCI Online Retail dataset processed into the project's cleaned CSV outputs.")

st.subheader("Definitions")
st.write("- Valid sales revenue uses the project's established valid_sales_revenue_record definition from preprocessing: positive quantity, positive unit price, and non-missing description.")
st.write("- Customer-level analysis requires non-missing CustomerID in addition to the valid-sales criteria.")
st.write("- Profitability metrics are not available because the dataset does not contain cost or profit fields.")
st.write("- Frequency is measured as transaction-record frequency because the dataset lacks an order identifier.")

st.subheader("Methods")
st.write("- RFM analysis uses recency, frequency, and monetary value at the customer level.")
st.write("- K-Means clustering uses standardized log-transformed RFM values.")
st.write("- Forecasting uses a chronological train/test split with a naive previous-month baseline and additional smoothing models over a 3-month forecast horizon.")

st.subheader("Limitations")
st.write("- No InvoiceNo or order identifier is available, so frequency is a transaction-record count rather than a true order count.")
st.write("- Only 13 monthly observations are available for forecasting.")
st.write("- CustomerID is missing for a substantial portion of records, so customer-level analyses are limited to eligible customers.")
st.write("- Forecasts are simple analytical extrapolations and are not guaranteed business outcomes.")
