# German Housing Price Prediction

## Project Overview

This project analyses historical housing prices across German cities and predicts future quarterly housing price trends using machine learning and time-series forecasting.

## Technologies

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- Statsmodels
- Streamlit
- Jupyter Notebook

## Machine Learning Models

1. Ridge Regression
2. Random Forest
3. XGBoost

## Forecasting Methods

1. Exponential Smoothing
2. Seasonal Naive

## Dataset

- 21 German cities
- 3 property categories
- 3,512 cleaned observations
- Historical period: 2005–2024

## Model Performance

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Ridge Regression | 705.285 | 945.947 | 0.607 |
| Random Forest | 560.330 | 724.335 | 0.770 |
| XGBoost | 375.614 | 499.677 | 0.890 |

## Forecasting

46 city-property combinations were evaluated, generating 184 quarterly predictions for 2025.

## Run the Application

Install dependencies:

pip install -r requirements.txt

Run:

streamlit run app.py

## Disclaimer

Predictions are estimates based on historical housing sale prices, not verified market quotations or rental-price predictions.
