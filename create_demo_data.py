import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent

SOURCE_PATH = (
    BASE_DIR / "data" / "processed" /
    "forecast_features_5stores.parquet"
)

OUTPUT_PATH = (
    BASE_DIR / "data" / "demo" /
    "forecast_demo_2017.parquet"
)

# Load the original dataset
df = pd.read_parquet(SOURCE_PATH)

# Keep records with forecast origins in 2017
demo_data = df[
    pd.to_datetime(df["forecast_origin"])
    >= pd.Timestamp("2017-01-01")
].copy()

# Create the output folder
OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

# Save the smaller dataset
demo_data.to_parquet(
    OUTPUT_PATH,
    index=False
)

# Show basic information
print("Demo records:", f"{len(demo_data):,}")
print("Stores:", demo_data["store_nbr"].nunique())
print("Product families:", demo_data["family"].nunique())
print(
    "File size (MB):",
    round(OUTPUT_PATH.stat().st_size / (1024**2), 2)
)