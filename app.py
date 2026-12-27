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

# Use the lightweight demo dataset
DATA_PATH = (
    BASE_DIR / "data" / "demo" /
    "forecast_demo_2017.parquet"
)

@st.cache_data
def load_forecast_data():
    return pd.read_parquet(DATA_PATH)

forecast_data = load_forecast_data()

model, feature_columns = load_model_artifacts()


# Dashboard title
st.title("Smart Retail Analytics")
st.caption("Sales Analysis & 7-Day Demand Forecasting")

# Keep technical information in an expandable section
with st.expander("Project & Model Details"):

    st.subheader("Project Overview")
    st.write(
        "An interactive retail analytics dashboard "
        "powered by an Extra Trees forecasting model."
    )

    st.subheader("Model Information")
    st.write("Model:", type(model).__name__)
    st.write("Number of features:", len(feature_columns))
    st.write("Overall Test MAE: 59.02")

    st.subheader("Dataset Information")
    st.write("Total records:", f"{len(forecast_data):,}")
    st.write(
        "Available stores:",
        forecast_data["store_nbr"].nunique()
    )
    st.write(
        "Product families:",
        forecast_data["family"].nunique()
    )

# Sidebar filters
with st.sidebar:
    st.title("Retail Intelligence")

    st.caption(
        "Explore sales performance and demand forecasts."
    )

    st.divider()

    st.subheader("Filters")

    selected_store = st.selectbox(
        "Store",
        options=sorted(forecast_data["store_nbr"].unique())
    )

    selected_family = st.selectbox(
        "Product Family",
        options=sorted(forecast_data["family"].unique())
    )

    st.divider()

    st.caption("Powered by Extra Trees Regression")

# Filter the dataset
filtered_data = forecast_data[
    (forecast_data["store_nbr"] == selected_store) &
    (forecast_data["family"] == selected_family)
].copy()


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

# Display sales KPIs in bordered cards
st.subheader("Sales Overview")

col1, col2, col3 = st.columns(3)

with col1:
    with st.container(border=True):
        st.metric(
            "Total Sales",
            f"{total_sales:,.0f}"
        )

with col2:
    with st.container(border=True):
        st.metric(
            "Average Daily Sales",
            f"{average_daily_sales:,.2f}"
        )

with col3:
    with st.container(border=True):
        st.metric(
            "Maximum Daily Sales",
            f"{max_daily_sales:,.0f}"
        )

# Historical sales chart
with st.container(border=True):

    st.subheader("Historical Sales Trend")

    st.caption(
        "Daily recorded sales for the selected store "
        "and product family."
    )

    st.line_chart(
        daily_sales["target_sales"],
        x_label="Date",
        y_label="Units Sold",
        height=350
    )

st.divider()
st.subheader("7-Day Demand Forecast")
st.caption(
    "Historical backtesting on the held-out 2017 test period. "
    "Predictions are compared with actual recorded sales. "
    "This is not a live future forecast."
)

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
        index=len(available_origins) - 1,
        format_func=lambda date: date.strftime("%Y-%m-%d")
    )

    forecast_rows = (
        test_period_data[
            test_period_data["forecast_origin"] == selected_origin
        ]
        .sort_values("horizon")
        .copy()
    )

    # Find the same weekdays from the previous week
    forecast_rows["previous_week_date"] = (
        forecast_rows["date"] - pd.Timedelta(days=7)
    )

    # Get historical sales available at forecast origin
    historical_sales = (
        daily_sales
        .reset_index()
    )

    historical_sales = historical_sales[
        historical_sales["date"] <= selected_origin
    ]

    # Match previous-week dates with historical sales
    forecast_rows = forecast_rows.merge(
        historical_sales.rename(
            columns={
                "date": "previous_week_date",
                "target_sales": "seasonal_naive_prediction"
            }
        ),
        on="previous_week_date",
        how="left"
    )

    # Check for missing historical sales
    if forecast_rows["seasonal_naive_prediction"].isna().any():
        st.error("Missing historical sales for Seasonal Naive.")
        st.stop()

    # Prepare Seasonal Naive predictions
    seasonal_predictions = forecast_rows[
        "seasonal_naive_prediction"
    ].to_numpy()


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

    # Naive baseline: predict the last observed sales
    baseline_predictions = forecast_rows[
        "sales_at_origin"
    ].to_numpy()

    # Prepare the chart
    forecast_chart = pd.DataFrame({
        "Date": forecast_rows["date"].to_numpy(),
        "Actual Sales": forecast_rows["target_sales"].to_numpy(),
        "Predicted Sales": predictions
    }).set_index("Date")

    # Display forecast chart in a clean container
    with st.container(border=True):

        st.subheader("Actual vs. Predicted Sales")

        st.caption(
            "Compare actual sales with Extra Trees predictions "
            "over the selected 7-day period."
        )

        st.line_chart(
            forecast_chart,
            x_label="Date",
            y_label="Units Sold",
            height=350
        )

    # Prepare detailed forecast results
forecast_table = forecast_chart.reset_index().copy()

forecast_table["Absolute Error"] = (
    forecast_table["Actual Sales"]
    - forecast_table["Predicted Sales"]
).abs()

# Display forecast details in a clean container
with st.container(border=True):

    st.subheader("Forecast Details")

    st.caption(
        "Daily actual sales, predicted sales, "
        "and absolute forecasting errors."
    )

    st.dataframe(
        forecast_table.round(2),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Date": st.column_config.DateColumn(
                "Date",
                format="YYYY-MM-DD"
            ),
            "Actual Sales": st.column_config.NumberColumn(
                "Actual Sales",
                format="%.0f"
            ),
            "Predicted Sales": st.column_config.NumberColumn(
                "Predicted Sales",
                format="%.2f"
            ),
            "Absolute Error": st.column_config.NumberColumn(
                "Absolute Error",
                format="%.2f"
            )
        }
    )

    # Calculate MAE for the selected 7-day forecast
    selected_mae = forecast_table["Absolute Error"].mean()

    st.metric(
        "Selected 7-Day MAE",
        f"{selected_mae:.2f}"
    )

    # Calculate MAE for all three forecasting methods
    actual_sales = forecast_rows["target_sales"].to_numpy()

    extra_trees_mae = abs(actual_sales - predictions).mean()

    naive_mae = abs(
        actual_sales - baseline_predictions
    ).mean()

    seasonal_naive_mae = abs(
        actual_sales - seasonal_predictions
    ).mean()

    # Display model comparison in KPI cards
    st.subheader("Model Comparison")

    st.caption(
        "Compare forecasting errors across three methods. "
        "Lower MAE indicates better performance."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        with st.container(border=True):
            st.metric(
                "Extra Trees MAE",
                f"{extra_trees_mae:,.2f}"
            )

    with col2:
        with st.container(border=True):
            st.metric(
                "Naive MAE",
                f"{naive_mae:,.2f}"
            )

    with col3:
        with st.container(border=True):
            st.metric(
                "Seasonal Naive MAE",
                f"{seasonal_naive_mae:,.2f}"
            )

    # Identify the best method for the selected week
    model_errors = {
        "Extra Trees": extra_trees_mae,
        "Naive": naive_mae,
        "Seasonal Naive": seasonal_naive_mae
    }

    best_model = min(model_errors, key=model_errors.get)

    st.success(
        f"Best method for this 7-day period: {best_model}"
    )