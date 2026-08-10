from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

ROOT = Path(__file__).resolve().parents[1]
CLEANED_DATA_PATH = ROOT / "data" / "processed" / "online_retail_cleaned.csv"
MONTHLY_FORECAST_PATH = ROOT / "data" / "processed" / "monthly_forecast.csv"
FORECAST_METRICS_PATH = ROOT / "data" / "processed" / "forecast_metrics.csv"
PLOT_DIR = ROOT / "reports" / "forecasting"


def load_valid_sales_transactions(path: str | Path | None = None) -> pd.DataFrame:
    """Load rows that match the project's established valid-sales revenue definition."""
    data_path = Path(path) if path is not None else CLEANED_DATA_PATH
    if not data_path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {data_path}")

    df = pd.read_csv(data_path)
    if "InvoiceDate" in df.columns:
        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")

    valid = df.loc[df["valid_sales_revenue_record"]].copy()
    valid = valid.dropna(subset=["InvoiceDate"])
    return valid


def build_monthly_series(transactions: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame, list[pd.Timestamp]]:
    monthly = (
        transactions.groupby(transactions["InvoiceDate"].dt.to_period("M"))["Revenue"]
        .sum()
        .sort_index()
        .to_frame("Revenue")
    )
    monthly.index = monthly.index.to_timestamp()
    monthly.index.name = "Month"
    monthly = monthly.asfreq("MS")

    full_index = pd.date_range(monthly.index.min(), monthly.index.max(), freq="MS")
    monthly_series = monthly.reindex(full_index)["Revenue"].astype(float)
    monthly_series.index.name = "Month"

    monthly_df = monthly_series.reset_index()
    monthly_df.columns = ["Month", "Revenue"]
    missing_months = list(monthly_series[monthly_series.isna()].index)
    return monthly_series, monthly_df, missing_months


def summarize_series(series: pd.Series) -> dict[str, Any]:
    month_over_month = series.pct_change().dropna()
    seasonal_profile = series.groupby(series.index.month).mean()
    trend_slope = float(np.polyfit(np.arange(len(series)), series.to_numpy(), 1)[0])

    return {
        "start_date": series.index.min(),
        "end_date": series.index.max(),
        "observations": int(len(series)),
        "mean_revenue": float(series.mean()),
        "std_revenue": float(series.std()),
        "min_revenue": float(series.min()),
        "max_revenue": float(series.max()),
        "avg_mom_change": float(month_over_month.mean()),
        "std_mom_change": float(month_over_month.std()),
        "trend_slope": trend_slope,
        "highest_month": series.idxmax(),
        "lowest_month": series.idxmin(),
        "seasonal_profile": seasonal_profile,
    }


def evaluate_models(series: pd.Series, test_size: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    if test_size is None:
        test_size = max(3, int(len(series) * 0.3))

    split_idx = len(series) - test_size
    train = series.iloc[:split_idx]
    test = series.iloc[split_idx:]
    test_index = test.index

    metrics_rows = []
    prediction_rows = []

    def add_result(name: str, predictions: pd.Series | np.ndarray, actuals: pd.Series) -> None:
        pred_array = np.asarray(predictions)
        actual_array = actuals.to_numpy()
        metrics_rows.append(
            {
                "model": name,
                "mae": float(mean_absolute_error(actual_array, pred_array)),
                "rmse": float(np.sqrt(mean_squared_error(actual_array, pred_array))),
                "train_months": int(len(train)),
                "test_months": int(len(test)),
            }
        )
        prediction_rows.append(pd.DataFrame({"Month": test_index, "model": name, "actual": actual_array, "predicted": pred_array}))

    naive_forecast = np.repeat(train.iloc[-1], len(test))
    add_result("naive_previous_month", naive_forecast, test)

    ses_model = ExponentialSmoothing(train, initialization_method="estimated").fit(optimized=True, remove_bias=False)
    ses_forecast = ses_model.forecast(len(test))
    add_result("exp_smoothing", ses_forecast, test)

    holt_model = ExponentialSmoothing(train, trend="add", initialization_method="estimated").fit(optimized=True, remove_bias=False)
    holt_forecast = holt_model.forecast(len(test))
    add_result("holt_trend", holt_forecast, test)

    sarimax_model = SARIMAX(
        train,
        order=(1, 0, 0),
        trend="c",
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)
    sarimax_forecast = sarimax_model.get_forecast(steps=len(test)).predicted_mean
    add_result("sarimax", sarimax_forecast, test)

    metrics = pd.DataFrame(metrics_rows)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    return metrics, predictions


def select_model(metrics: pd.DataFrame) -> str:
    ranked = metrics.sort_values(["mae", "rmse", "model"], ascending=[True, True, True]).reset_index(drop=True)
    return str(ranked.loc[0, "model"])


def fit_selected_model(series: pd.Series, model_name: str, horizon: int) -> tuple[pd.Series, pd.DataFrame | None]:
    if model_name == "naive_previous_month":
        forecast_values = pd.Series(np.repeat(series.iloc[-1], horizon), index=pd.date_range(series.index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS"))
        return forecast_values, None

    if model_name == "exp_smoothing":
        fitted_model = ExponentialSmoothing(series, initialization_method="estimated").fit(optimized=True, remove_bias=False)
        forecast_values = fitted_model.forecast(horizon)
        return forecast_values, None

    if model_name == "holt_trend":
        fitted_model = ExponentialSmoothing(series, trend="add", initialization_method="estimated").fit(optimized=True, remove_bias=False)
        forecast_values = fitted_model.forecast(horizon)
        return forecast_values, None

    fitted_model = SARIMAX(
        series,
        order=(1, 0, 0),
        trend="c",
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)
    forecast_result = fitted_model.get_forecast(steps=horizon)
    forecast_values = forecast_result.predicted_mean
    intervals = pd.DataFrame(
        {
            "forecast_lower": forecast_result.conf_int(alpha=0.05).iloc[:, 0].to_numpy(),
            "forecast_upper": forecast_result.conf_int(alpha=0.05).iloc[:, 1].to_numpy(),
        },
        index=forecast_values.index,
    )
    return forecast_values, intervals


def create_visualizations(series: pd.Series, metrics: pd.DataFrame, predictions: pd.DataFrame, forecast_values: pd.Series, forecast_intervals: pd.DataFrame | None, selected_model: str, output_dir: str | Path | None = None) -> list[Path]:
    output_dir = Path(output_dir) if output_dir is not None else PLOT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-whitegrid")

    fig, ax = plt.subplots(figsize=(10, 4))
    series.plot(ax=ax, marker="o", linewidth=2, label="Historical monthly revenue")
    ax.set_title("Historical Monthly Valid Sales Revenue")
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue")
    ax.legend()
    fig.tight_layout()
    hist_path = output_dir / "historical_monthly_revenue.png"
    fig.savefig(hist_path, dpi=200)
    plt.close(fig)

    test_size = int(metrics.iloc[0]["test_months"])
    split_idx = len(series) - test_size
    train_series = series.iloc[:split_idx]
    test_series = series.iloc[split_idx:]

    fig, ax = plt.subplots(figsize=(10, 4))
    train_series.plot(ax=ax, marker="o", label="Training")
    test_series.plot(ax=ax, marker="o", label="Test")
    ax.axvline(train_series.index[-1], color="red", linestyle="--", label="Train/Test split")
    ax.set_title("Chronological Train/Test Split")
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue")
    ax.legend()
    fig.tight_layout()
    split_path = output_dir / "train_test_split.png"
    fig.savefig(split_path, dpi=200)
    plt.close(fig)

    metrics_long = metrics.melt(id_vars=["model"], value_vars=["mae", "rmse"], var_name="metric", value_name="value")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=metrics_long, x="model", y="value", hue="metric", ax=ax)
    ax.set_title("Forecast Model Comparison")
    ax.set_xlabel("Model")
    ax.set_ylabel("Error")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    comparison_path = output_dir / "model_comparison.png"
    fig.savefig(comparison_path, dpi=200)
    plt.close(fig)

    selected_predictions = predictions[predictions["model"] == selected_model]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(selected_predictions["Month"], selected_predictions["actual"], marker="o", label="Actual")
    ax.plot(selected_predictions["Month"], selected_predictions["predicted"], marker="o", linestyle="--", label="Predicted")
    ax.set_title(f"Actual vs Predicted Test Period ({selected_model})")
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue")
    ax.legend()
    fig.tight_layout()
    test_path = output_dir / "actual_vs_predicted_test.png"
    fig.savefig(test_path, dpi=200)
    plt.close(fig)

    future_index = forecast_values.index
    fig, ax = plt.subplots(figsize=(8, 4))
    series.plot(ax=ax, marker="o", label="Historical")
    ax.plot(pd.Index(future_index), forecast_values, marker="o", linestyle="--", color="C1", label="Forecast")
    if forecast_intervals is not None:
        ax.fill_between(pd.Index(future_index), forecast_intervals["forecast_lower"], forecast_intervals["forecast_upper"], color="C1", alpha=0.15, label="Prediction interval")
    ax.set_title("Future Forecast")
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue")
    ax.legend()
    fig.tight_layout()
    forecast_path = output_dir / "future_forecast.png"
    fig.savefig(forecast_path, dpi=200)
    plt.close(fig)

    return [hist_path, split_path, comparison_path, test_path, forecast_path]


def run_forecasting(output_dir: str | Path | None = None) -> dict[str, Any]:
    transactions = load_valid_sales_transactions()
    monthly_series, monthly_df, missing_months = build_monthly_series(transactions)
    clean_series = monthly_series.dropna()

    if len(clean_series) < 6:
        raise ValueError("The monthly series is too short for reliable forecasting.")

    summary = summarize_series(clean_series)
    metrics, predictions = evaluate_models(clean_series)
    selected_model = select_model(metrics)
    forecast_values, forecast_intervals = fit_selected_model(clean_series, selected_model, horizon=3)

    forecast_dates = forecast_values.index
    forecast_frame = pd.DataFrame(
        {
            "Month": list(clean_series.index) + list(forecast_dates),
            "actual_revenue": [float(value) for value in list(clean_series.to_numpy())] + [np.nan] * len(forecast_dates),
            "forecast_revenue": [np.nan] * len(clean_series) + [float(value) for value in forecast_values.to_numpy()],
            "forecast_lower": [np.nan] * len(clean_series) + ([float(value) for value in forecast_intervals["forecast_lower"].to_numpy()] if forecast_intervals is not None else [np.nan] * len(forecast_dates)),
            "forecast_upper": [np.nan] * len(clean_series) + ([float(value) for value in forecast_intervals["forecast_upper"].to_numpy()] if forecast_intervals is not None else [np.nan] * len(forecast_dates)),
            "series_type": (["historical"] * len(clean_series)) + (["forecast"] * len(forecast_dates)),
            "selected_model": [selected_model] * (len(clean_series) + len(forecast_dates)),
        }
    )

    metrics = metrics.assign(selected_model=lambda df: df["model"].eq(selected_model))
    metrics.to_csv(FORECAST_METRICS_PATH, index=False)
    forecast_frame.to_csv(MONTHLY_FORECAST_PATH, index=False)

    plot_paths = create_visualizations(clean_series, metrics, predictions, forecast_values, forecast_intervals, selected_model, output_dir=output_dir)

    return {
        "transactions": transactions,
        "monthly_series": clean_series,
        "monthly_df": monthly_df,
        "missing_months": missing_months,
        "summary": summary,
        "metrics": metrics,
        "predictions": predictions,
        "selected_model": selected_model,
        "forecast_values": forecast_values,
        "forecast_intervals": forecast_intervals,
        "plot_paths": plot_paths,
    }


if __name__ == "__main__":
    result = run_forecasting(output_dir=PLOT_DIR)
    print(f"Date range: {result['summary']['start_date']} to {result['summary']['end_date']}")
    print(f"Observations: {result['summary']['observations']}")
    print(f"Missing months: {len(result['missing_months'])}")
    print("\nModel metrics:")
    print(result["metrics"].to_string(index=False))
    print(f"\nSelected model: {result['selected_model']}")
    print("\nForecast horizon: 3 months")
    print(result["forecast_values"].to_string())
