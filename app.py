
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import os

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="German Housing Price Prediction",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 German Housing Price Prediction")

st.write(
    "Explore historical housing prices and quarterly "
    "forecasts across German cities."
)

# =====================================================
# 2. PROJECT FILE PATHS
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

historical_path = os.path.join(
    OUTPUT_DIR,
    "cleaned_housing_dataset.csv"
)

forecast_path = os.path.join(
    OUTPUT_DIR,
    "future_housing_price_forecasts.csv"
)

performance_path = os.path.join(
    OUTPUT_DIR,
    "model_performance_comparison.csv"
)

# =====================================================
# 3. CHECK REQUIRED FILES
# =====================================================

required_files = {
    "Historical dataset": historical_path,
    "Future forecast dataset": forecast_path
}

missing_files = []

for file_name, file_path in required_files.items():

    if not os.path.exists(file_path):
        missing_files.append(file_name + ": " + file_path)

if missing_files:

    st.error("Required project files are missing.")

    for file in missing_files:
        st.write(file)

    st.stop()

# =====================================================
# 4. LOAD DATASETS
# =====================================================

@st.cache_data
def load_data():

    historical_data = pd.read_csv(historical_path)

    forecast_data = pd.read_csv(forecast_path)

    if os.path.exists(performance_path):

        performance_data = pd.read_csv(
            performance_path
        )

    else:
        performance_data = pd.DataFrame()

    return (
        historical_data,
        forecast_data,
        performance_data
    )


try:

    historical, forecasts, performance = load_data()

except Exception as e:

    st.error(f"Dataset loading error: {e}")
    st.stop()

# =====================================================
# 5. DATA VALIDATION
# =====================================================

historical_required = [
    "city",
    "property_type",
    "year",
    "quarter",
    "price_m2"
]

forecast_required = [
    "City",
    "Property_Type",
    "Forecast_Quarter",
    "Exponential_Smoothing",
    "Seasonal_Naive"
]

missing_historical = [
    col for col in historical_required
    if col not in historical.columns
]

missing_forecast = [
    col for col in forecast_required
    if col not in forecasts.columns
]

if missing_historical:

    st.error(
        f"Historical dataset is missing columns: "
        f"{missing_historical}"
    )

    st.stop()

if missing_forecast:

    st.error(
        f"Forecast dataset is missing columns: "
        f"{missing_forecast}"
    )

    st.stop()

# =====================================================
# 6. CLEAN DATA
# =====================================================

historical["city"] = (
    historical["city"].astype(str).str.strip()
)

historical["property_type"] = (
    historical["property_type"]
    .astype(str)
    .str.strip()
    .str.lower()
)

forecasts["City"] = (
    forecasts["City"].astype(str).str.strip()
)

forecasts["Property_Type"] = (
    forecasts["Property_Type"]
    .astype(str)
    .str.strip()
    .str.lower()
)

for col in ["year", "quarter", "price_m2"]:

    historical[col] = pd.to_numeric(
        historical[col],
        errors="coerce"
    )

for col in [
    "Exponential_Smoothing",
    "Seasonal_Naive"
]:

    forecasts[col] = pd.to_numeric(
        forecasts[col],
        errors="coerce"
    )

historical = historical.dropna(
    subset=[
        "city",
        "property_type",
        "year",
        "quarter",
        "price_m2"
    ]
)

forecasts = forecasts.dropna(
    subset=[
        "City",
        "Property_Type",
        "Forecast_Quarter"
    ]
)

# =====================================================
# 7. SIDEBAR FILTERS
# =====================================================

st.sidebar.header("🏙️ Prediction Settings")

cities = sorted(
    historical["city"].unique().tolist()
)

property_types = sorted(
    historical["property_type"].unique().tolist()
)

if not cities or not property_types:

    st.error("No valid city or property data available.")

    st.stop()

selected_city = st.sidebar.selectbox(
    "Select German City",
    cities,
    index=(
        cities.index("München")
        if "München" in cities else 0
    )
)

selected_property = st.sidebar.selectbox(
    "Select Property Type",
    property_types,
    index=(
        property_types.index("apartment")
        if "apartment" in property_types else 0
    )
)

st.sidebar.divider()

st.sidebar.info(
    "Select a city and property category "
    "to explore its historical prices and forecasts."
)

# =====================================================
# 8. FILTER DATASETS
# =====================================================

historical_filtered = historical[
    (historical["city"] == selected_city) &
    (historical["property_type"] == selected_property)
].copy()

forecast_filtered = forecasts[
    (forecasts["City"] == selected_city) &
    (forecasts["Property_Type"] == selected_property)
].copy()

historical_filtered = historical_filtered.sort_values(
    ["year", "quarter"]
)

forecast_filtered = forecast_filtered.sort_values(
    "Forecast_Quarter"
)

if historical_filtered.empty:

    st.error(
        f"No historical records found for "
        f"{selected_city} - {selected_property}."
    )

    st.stop()

# =====================================================
# 9. HOUSING MARKET OVERVIEW
# =====================================================

st.subheader("📊 Housing Market Overview")

latest_price = historical_filtered.iloc[-1]["price_m2"]

average_price = historical_filtered["price_m2"].mean()

latest_year = int(
    historical_filtered.iloc[-1]["year"]
)

latest_quarter = int(
    historical_filtered.iloc[-1]["quarter"]
)

if not forecast_filtered.empty:

    forecast_price = forecast_filtered.iloc[-1][
        "Exponential_Smoothing"
    ]

else:

    forecast_price = None

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Latest Historical Price",
        f"€{latest_price:,.0f}/m²"
    )

with col2:

    st.metric(
        "Historical Average",
        f"€{average_price:,.0f}/m²"
    )

with col3:

    st.metric(
        "2025 Q4 ETS Forecast",
        (
            f"€{forecast_price:,.0f}/m²"
            if pd.notna(forecast_price)
            and forecast_price is not None
            else "Unavailable"
        )
    )

with col4:

    st.metric(
        "Forecast Quarters",
        len(forecast_filtered)
    )

st.caption(
    f"Latest historical observation: "
    f"{latest_year} Q{latest_quarter}"
)

# =====================================================
# 10. HISTORICAL AND FORECAST CHART
# =====================================================

st.subheader(
    "📈 Historical and Forecast Housing Prices"
)

fig, ax = plt.subplots(figsize=(13, 5))

historical_labels = (
    historical_filtered["year"].astype(int).astype(str)
    + "-Q"
    + historical_filtered["quarter"].astype(int).astype(str)
)

ax.plot(
    historical_labels,
    historical_filtered["price_m2"],
    label="Historical Prices",
    linewidth=2
)

if not forecast_filtered.empty:

    ax.plot(
        forecast_filtered["Forecast_Quarter"],
        forecast_filtered["Exponential_Smoothing"],
        marker="o",
        linestyle="--",
        label="Exponential Smoothing"
    )

    ax.plot(
        forecast_filtered["Forecast_Quarter"],
        forecast_filtered["Seasonal_Naive"],
        marker="s",
        linestyle=":",
        label="Seasonal Naive"
    )

ax.set_title(
    f"{selected_city} - {selected_property} "
    "Housing Price Trends"
)

ax.set_xlabel("Quarter")

ax.set_ylabel("Housing Price (€ per m²)")

ax.tick_params(
    axis="x",
    rotation=90
)

ax.legend()

ax.grid(alpha=0.3)

fig.tight_layout()

st.pyplot(fig)

plt.close(fig)

# =====================================================
# 11. FUTURE FORECAST TABLE
# =====================================================

st.subheader("🔮 Future Housing Price Predictions")

if not forecast_filtered.empty:

    display_forecast = forecast_filtered[
        [
            "Forecast_Quarter",
            "Exponential_Smoothing",
            "Seasonal_Naive"
        ]
    ].copy()

    display_forecast.columns = [
        "Forecast Quarter",
        "Exponential Smoothing (€)",
        "Seasonal Naive (€)"
    ]

    st.dataframe(
        display_forecast.round(2),
        use_container_width=True,
        hide_index=True
    )

else:

    st.warning(
        "No future forecasts available for this selection."
    )

# =====================================================
# 12. MODEL PERFORMANCE COMPARISON
# =====================================================

st.subheader("🤖 Regression Model Performance")

if not performance.empty:

    st.dataframe(
        performance.round(3),
        use_container_width=True,
        hide_index=True
    )

else:

    st.info(
        "Regression performance comparison file "
        "is currently unavailable."
    )

# =====================================================
# 13. FORECASTING MODEL PERFORMANCE
# =====================================================

st.subheader("📉 Forecasting Model Evaluation")

forecast_comparison_path = os.path.join(
    OUTPUT_DIR,
    "forecast_model_comparison.csv"
)

if os.path.exists(forecast_comparison_path):

    forecast_comparison = pd.read_csv(
        forecast_comparison_path
    )

    st.dataframe(
        forecast_comparison.round(2),
        use_container_width=True
    )

else:

    st.info(
        "Forecasting comparison results are unavailable."
    )

# =====================================================
# 14. PROJECT INFORMATION
# =====================================================

st.divider()

st.subheader("ℹ️ About This Project")

st.write(
    """
    This application analyses historical housing prices
    across German cities and generates quarterly
    predictions using machine learning and time-series
    forecasting methods.

    **Regression Models:**
    - Ridge Regression
    - Random Forest
    - XGBoost

    **Forecasting Methods:**
    - Seasonal Naive
    - Exponential Smoothing
    """
)

st.caption(
    "Forecasts are model-generated estimates based on "
    "historical housing sale prices. They are not "
    "verified market quotations or actual rental prices."
)

st.caption(
    "Project: Predictive Analysis of Housing Prices "
    "in German Metropolitan Areas."
)

