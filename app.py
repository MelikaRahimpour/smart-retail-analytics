import streamlit as st
import joblib
from pathlib import Path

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

# Configure the dashboard
st.set_page_config(
    page_title="Smart Retail Analytics",
    page_icon="📊",
    layout="wide"
)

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