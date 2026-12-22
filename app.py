import streamlit as st
import joblib
from pathlib import Path

# Configure the dashboard
st.set_page_config(
    page_title="Smart Retail Analytics",
    page_icon="📊",
    layout="wide"
)

# Define model file paths
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "models" /
    "extra_trees_forecaster_compressed.joblib"
)

FEATURES_PATH = (
    BASE_DIR / "models" /
    "feature_columns.joblib"
)

# Load model artifacts once and cache them
@st.cache_resource
def load_model_artifacts():
    model = joblib.load(MODEL_PATH)
    features = joblib.load(FEATURES_PATH)

    return model, features

import pandas as pd

DATA_PATH = (
    BASE_DIR / "data" / "processed" /
    "forecast_features_5stores.parquet"
)

@st.cache_data
def load_forecast_data():
    return pd.read_parquet(DATA_PATH)

forecast_data = load_forecast_data()

model, feature_columns = load_model_artifacts()


# Dashboard title
st.title("📊 Smart Retail Analytics & Demand Forecasting")

st.write(
    "An interactive dashboard for retail sales analysis "
    "and 7-day demand forecasting."
)

st.divider()

# Project information
st.subheader("Project Overview")

st.write(
    "This project uses machine learning to analyze "
    "historical retail sales and forecast future demand."
)

# Display key information
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Stores Analyzed", 5)

with col2:
    st.metric("Forecast Horizon", "7 Days")

with col3:
    st.metric("Test MAE", "59.02")

st.divider()

st.subheader("Forecasting Model")

st.success("Extra Trees model loaded successfully!")

st.write("Model:", type(model).__name__)
st.write("Number of features:", len(feature_columns))

st.divider()

st.subheader("Forecasting Dataset")

st.write("Total records:", f"{len(forecast_data):,}")

st.write(
    "Available stores:",
    sorted(forecast_data["store_nbr"].unique().tolist())
)

st.write(
    "Product families:",
    forecast_data["family"].nunique()
)

st.divider()

st.subheader("Explore Store and Product Data")

# Store selection
selected_store = st.selectbox(
    "Select a Store",
    options=sorted(forecast_data["store_nbr"].unique())
)

# Product family selection
selected_family = st.selectbox(
    "Select a Product Family",
    options=sorted(forecast_data["family"].unique())
)

# Filter the dataset
filtered_data = forecast_data[
    (forecast_data["store_nbr"] == selected_store) &
    (forecast_data["family"] == selected_family)
].copy()

# Show the number of matching records
st.write(
    "Matching records:",
    f"{len(filtered_data):,}"
)

# Prepare unique daily sales observations
daily_sales = (
    filtered_data[["date", "target_sales"]]
    .drop_duplicates(subset=["date"])
    .sort_values("date")
    .set_index("date")
)

# Calculate sales KPIs
total_sales = daily_sales["target_sales"].sum()
average_daily_sales = daily_sales["target_sales"].mean()
max_daily_sales = daily_sales["target_sales"].max()

# Display sales KPIs
st.subheader("Sales Summary")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Sales", f"{total_sales:,.0f}")

with col2:
    st.metric("Average Daily Sales", f"{average_daily_sales:,.2f}")

with col3:
    st.metric("Maximum Daily Sales", f"{max_daily_sales:,.0f}")

st.divider()

st.subheader("Historical Sales Trend")

st.line_chart(
    daily_sales["target_sales"],
    x_label="Date",
    y_label="Sales"
)

st.divider()
st.subheader("7-Day Demand Forecast")

# Find forecast origins that have all seven horizons
# Use the held-out 2017 test period for backtesting
test_period_data = filtered_data[
    (filtered_data["forecast_origin"] > pd.Timestamp("2017-04-30")) &
    (filtered_data["date"] > pd.Timestamp("2017-04-30"))
].copy()

# Count forecasting horizons for each origin
available_origins = (
    test_period_data.groupby("forecast_origin")["horizon"]
    .nunique()
)

# Keep only origins with all seven horizons
available_origins = (
    available_origins[available_origins == 7]
    .index.sort_values()
)


if len(available_origins) == 0:
    st.warning("No complete 7-day forecasts available.")
else:
    selected_origin = st.selectbox(
        "Select Forecast Origin",
        options=available_origins,
        index=len(available_origins) - 1
    )

    forecast_rows = (
        test_period_data[
            test_period_data["forecast_origin"] == selected_origin
        ]
        .sort_values("horizon")
        .copy()
    )


    safe_feature_cols = [
    "store_nbr", "family", "horizon",
    "sales_at_origin", "sales_1_day_before_origin",
    "sales_7_days_before_origin", "sales_14_days_before_origin",
    "origin_rolling_mean_7", "origin_rolling_std_7",
    "month", "day_of_week", "is_weekend",
    "is_holiday", "is_work_day", "type", "cluster"
    ]

    # Prepare model features without is_event
    model_features = pd.get_dummies(
       forecast_rows[safe_feature_cols],
       columns=["family", "type"],
       dtype="int8"
    )

    # Match training feature order
    model_features = model_features.reindex(
       columns=feature_columns,
       fill_value=0
    )

    # Predict sales
    predictions = model.predict(model_features)
    predictions = predictions.clip(min=0)

    # Prepare the chart
    forecast_chart = pd.DataFrame({
        "Date": forecast_rows["date"].to_numpy(),
        "Actual Sales": forecast_rows["target_sales"].to_numpy(),
        "Predicted Sales": predictions
    }).set_index("Date")

    st.line_chart(forecast_chart)

    # Display detailed forecast results
    st.subheader("Forecast Details")

    forecast_table = forecast_chart.reset_index().copy()

    forecast_table["Absolute Error"] = (
        forecast_table["Actual Sales"]
        - forecast_table["Predicted Sales"]
    ).abs()

    st.dataframe(
        forecast_table.round(2),
        use_container_width=True,
        hide_index=True
    )