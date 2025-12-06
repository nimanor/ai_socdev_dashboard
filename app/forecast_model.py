"""
forecast_model.py

This script prepares, fills gaps in, and forecasts education indicator data from 2000 to 2028.
It covers five developing countries and utilises Prophet, a tool developed by Meta. The results provide the data foundation
for Study 2 (AI Forecast Dashboard Evaluation) and Study 3 (Final Validation).

Outputs:
    - ../data_clean/education_clean_forecast.csv: interpolated dataset (2000–2023)
    - ../data_clean/education_forecasts.csv: final forecasts (2000–2028)
"""

# Import libraries for file handling, data manipulation, and forecasting.
import os # For managing file paths and creating folders.
import pandas as pd # For manipulating, cleaning, and exporting data.
from prophet import Prophet # Prophet library is used for time-series forecasting.

# Load the cleaned education dataset created by merge_data.ipynb.
df = pd.read_csv("../data_clean/education_clean.csv") # Reads education indicators for each country.

# Convert the year column to integers for consistency.
df["year"] = df["year"].astype(int)

# Create an empty list to store interpolated dataframes for each country and indicator pair.
cleaned = []

# Loop through each country and indicator to ensure all years are included.
for (country, indicator), group in df.groupby(["country", "indicator"]):
    # Create a complete year sequence for 2000 to 2023 to fill in any missing years.
    full = pd.DataFrame({"year": range(2000, 2023)})
    full["country"] = country
    full["indicator"] = indicator

    # Merge the existing data with the full year list to show any missing values.
    merged = full.merge(group, on=["country", "indicator", "year"], how="left")

    # Fill in missing values by interpolating across the years.
    merged["value"] = merged["value"].interpolate(limit_direction="both")

    # Append the cleaned data to the main list.
    cleaned.append(merged)

# Combine all the cleaned country and indicator data into one dataset.
df_full = pd.concat(cleaned, ignore_index=True)

# Save the cleaned and filled data for the model.
df_full.to_csv("../data_clean/education_clean_forecast.csv", index=False)
print("Saved: education_clean_forecast.csv (cleaned & interpolated)")

# Completion Summary.
print(df_full.isna().sum())
print(f"Interpolation complete. {len(df_full)} rows saved.")

# Forecast using Prophet for 2000 to 2028.

# Define input and output paths.
input_path = "../data_clean/education_clean_forecast.csv"
output_path = "../data_clean/education_forecasts.csv"

# Read the interpolated dataset for forecasting.
df = pd.read_csv(input_path)

# List to store forecasts for each country and indicator pair.
all_forecasts = []

# Display a summary of the dataset before forecasting.
print(f"Loaded {len(df)} rows ({df['country'].nunique()} countries, {df['indicator'].nunique()} indicators)\n")

# Forecast Loop: Iterate over all countries and indicators.
for (country, indicator), group in df.groupby(["country", "indicator"]):

    # Prophet requires column names "ds" for date and "y" for value.
    data = group.rename(columns={"year": "ds", "value": "y"})[["ds", "y"]]
    data["ds"] = pd.to_datetime(data["ds"], format="%Y")  # Convert year integers to datetime objects.

    # Skip any series with less than two data points, since Prophet needs at least two.
    if data["y"].dropna().shape[0] < 2:
        print(f"Skipping {country} - {indicator}: insufficient data.")
        continue

    # Fit the Prophet model to the data for each country and indicator.
    model = Prophet(yearly_seasonality=False, # Education data is yearly, so we turn off seasonal components.
                    daily_seasonality=False, 
                    weekly_seasonality=False)
    model.fit(data)

    # Extend time frame up to 2028 for forecasting.
    last_year = int(data["ds"].dt.year.max()) # Identify last observed year.
    forecast_years = list(range(last_year + 1, 2029)) # Make a list of forecast years (2024 to 2028).
    future = pd.DataFrame({"ds": pd.to_datetime(forecast_years, format="%Y")})

    # Combine historical and future periods for a continuous output.
    full_future = pd.concat([data[["ds"]], future]).drop_duplicates().sort_values("ds")

    # Generate forecast values (yhat = predicted mean, yhat_lower/upper = uncertainty bounds).
    forecast = model.predict(full_future)
    forecast["year"] = forecast["ds"].dt.year

    # Label the data as Observed, Fitted, or Forecast.
    forecast["data_type"] = "Fitted" # Default label for fitted model values.
    forecast.loc[forecast["year"] > last_year, "data_type"] = "Forecast"
    forecast.loc[forecast["year"].isin(data["ds"].dt.year.unique()), "data_type"] = "Observed"

    # Add country and indicator info for tracking.
    forecast["country"] = country
    forecast["indicator"] = indicator

    # Select only the columns needed for export.
    output = forecast[["year", "yhat", "yhat_lower", "yhat_upper", "country", "indicator", "data_type"]]

    # Append the result to the main list.
    all_forecasts.append(output)

    print(f"{country:12s} | {indicator:25s} | Forecast range: {output['year'].min()}–{output['year'].max()}")

# Combine all forecasts and export.
forecast_df = pd.concat(all_forecasts, ignore_index=True) # Merge all forecasted data into one DataFrame.
os.makedirs(os.path.dirname(output_path), exist_ok=True) # Ensure the output directory exists before saving.
forecast_df.to_csv(output_path, index=False) # Save final dataset with both observed and forecasted data.

# Completion Summary.
print("Forecasting complete!")
print(f"Years: {forecast_df['year'].min()}–{forecast_df['year'].max()}")
print(f"Countries: {forecast_df['country'].nunique()} | Indicators: {forecast_df['indicator'].nunique()}")
print(f"Saved to: {output_path}")