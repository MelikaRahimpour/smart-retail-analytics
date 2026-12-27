
# Smart Retail Analytics & Demand Forecasting

An end-to-end machine learning project for retail sales analysis and 7-day demand forecasting, with an interactive Streamlit dashboard.

## Project Overview

This project explores historical retail sales data to identify sales patterns and evaluate machine learning methods for short-term demand forecasting.

The project includes:
- Exploratory Data Analysis (EDA)
- Feature Engineering
- Machine Learning Model Development
- Time-based Model Evaluation
- Interactive Sales Analytics Dashboard
- Historical 7-Day Forecast Backtesting

## Dataset

The project uses the Store Sales dataset from the Kaggle forecasting competition.

The analysis focuses on:
- 5 stores
- 33 product families
- Historical sales and calendar-related features

A lightweight 2017 demo dataset is included in the repository to support dashboard execution.

## Machine Learning Model

The final forecasting model is an Extra Trees Regressor.

The model uses historical sales patterns, lag features, rolling statistics, calendar information, and store characteristics to predict sales across a 7-day forecasting horizon.


## Model Performance

The final Extra Trees model was evaluated on a held-out 2017 test set using a time-based data split.

| Metric | Extra Trees | Naive Baseline |
|---|---:|---:|
| MAE | 59.02 | 137.64 |
| RMSE | 196.09 | 470.96 |

The Extra Trees model achieved a **57.1% reduction in MAE** compared with the naive baseline.

### Evaluation Notes

- The reported metrics summarize performance across the test dataset, including multiple stores, product families, and forecast horizons.
- Forecasting performance may vary by store, product family, and forecast date.
- The Streamlit dashboard supports historical 7-day backtesting, not live future forecasting.
- The dashboard also compares Extra Trees with Last Observed Sales and Seasonal Naive baselines for a selected 7-day window.


## Project Structure

```text
Smart_Retail_Analytics/
├── app.py
├── create_demo_data.py
├── requirements.txt
├── README.md
├── data/
│   └── demo/
│       └── forecast_demo_2017.parquet
├── models/
│   ├── extra_trees_forecaster_compressed.joblib
│   └── feature_columns.joblib
└── notebooks/
    ├── EDA_01.ipynb
    ├── Feature_Engineering_02.ipynb
    └── Modeling_03.ipynb
```

### Key Files

- `app.py`: Interactive Streamlit dashboard for sales analytics and historical forecasting.
- `create_demo_data.py`: Generates the lightweight demo dataset from the locally processed data.
- `requirements.txt`: Python dependencies required to run the dashboard.
- `data/demo/forecast_demo_2017.parquet`: Sample dataset included for dashboard demonstrations.
- `models/`: Trained Extra Trees model and its feature-column configuration.
- `notebooks/`: Exploratory analysis, feature engineering, and model development.


## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/MelikaRahimpour/smart-retail-analytics.git
cd smart-retail-analytics
```

### 2. Create a Virtual Environment

Using Python 3.13:

```bash
python -m venv .venv
```

Activate the environment:

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the Dashboard

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

`http://localhost:8501`

### Dashboard Features

- Select a store and product family.
- Explore historical sales trends and summary metrics.
- View 7-day historical demand forecasts.
- Compare predictions with actual sales.
- Compare Extra Trees, Naive, and Seasonal Naive forecasting methods.

**Note:** The dashboard uses a lightweight 2017 demo dataset. It performs historical backtesting rather than forecasting live future sales.


## Dashboard Preview
### Sales Analytics Overview

Explore historical sales trends and key retail performance metrics.

![Dashboard Overview](assets/dashboard_overview_1.png)

### Demand Forecasting

Visualize 7-day demand forecasts and compare predicted sales with actual sales.

![Demand Forecast](assets/dashboard_overview_2.png)

### Forecast Details

Inspect daily sales predictions and absolute forecasting errors.

![Forecast Details](assets/forecast_details.png)

### Model Comparison

Compare the forecasting performance of Extra Trees, Naive, and Seasonal Naive methods.

![Model Comparison](assets/model_comparison.png)
