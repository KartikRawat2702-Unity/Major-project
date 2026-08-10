import streamlit as st
import plotly.express as px

from dashboard.dashboard_utils import format_currency, format_number, load_processed_data

st.set_page_config(page_title="Forecasting", page_icon="🔮", layout="wide")

payload = load_processed_data()
forecast_metrics = payload["forecast_metrics"].copy()
monthly_forecast = payload["monthly_forecast"].copy()

st.title("Forecasting")
st.caption("Forecast based on the corrected valid-sales revenue population.")

st.info("The source dataset contains only 13 monthly observations, so the forecast is intended as a simple analytical extrapolation rather than a guaranteed business prediction.")

selected_model = forecast_metrics.loc[forecast_metrics["selected_model"], "model"].iloc[0] if forecast_metrics["selected_model"].any() else None

if selected_model is None:
    st.error("No selected model was found in the forecast metrics output.")
    st.stop()

st.subheader("Model Comparison")
fig = px.bar(forecast_metrics, x="model", y="mae", color="model", title="MAE by Model")
fig.update_layout(template="plotly_white")
st.plotly_chart(fig, width="stretch")

st.subheader("Test Period Actual vs Predicted")
plot_df = monthly_forecast[monthly_forecast["series_type"] == "forecast"]
# The output file contains historical rows and forecast rows; use the forecast rows here for display.
fig = px.line(monthly_forecast[monthly_forecast["series_type"] == "historical"], x="Month", y="actual_revenue", markers=True, title="Historical Actuals")
fig.add_scatter(x=monthly_forecast[monthly_forecast["series_type"] == "forecast"]["Month"], y=monthly_forecast[monthly_forecast["series_type"] == "forecast"]["forecast_revenue"], mode="lines+markers", name="Forecast")
fig.update_layout(template="plotly_white")
st.plotly_chart(fig, width="stretch")

st.subheader("Selected Model")
st.write(f"Selected model: {selected_model}")

st.subheader("Future Forecast")
forecast_rows = monthly_forecast[monthly_forecast["series_type"] == "forecast"].copy()
forecast_rows["forecast_revenue"] = forecast_rows["forecast_revenue"].astype(float)
fig = px.line(forecast_rows, x="Month", y="forecast_revenue", markers=True, title="Future Forecast")
fig.update_layout(template="plotly_white")
st.plotly_chart(fig, width="stretch")

st.subheader("Metrics")
metrics_display = forecast_metrics[["model", "mae", "rmse"]].copy()
metrics_display["mae"] = metrics_display["mae"].round(2)
metrics_display["rmse"] = metrics_display["rmse"].round(2)
st.dataframe(metrics_display, width="stretch")
