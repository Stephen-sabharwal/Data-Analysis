# data_cleaning.py
import pandas as pd
import numpy as np

print("Loading and cleaning datasets...")

# Load the datasets
bat_landings = pd.read_csv('dataset1.csv')
obs_periods = pd.read_csv('dataset2.csv')

# --- Clean Dataset1: Bat Landings ---
print("\nCleaning Bat Landings data...")

# 1. Convert date/time columns
datetime_cols = ['start_time', 'rat_period_start', 'rat_period_end', 'sunset_time']
for col in datetime_cols:
    bat_landings[col] = pd.to_datetime(bat_landings[col], dayfirst=True)  # dayfirst=True for DD/MM/YYYY format

# 2. Handle missing values in 'habit'
# Since only 41 out of 907 are missing (~4.5%), we'll create a new category 'unknown'
bat_landings['habit'] = bat_landings['habit'].fillna('unknown')

# 3. Create new features
# Flag for rat presence
bat_landings['rats_present'] = bat_landings['rat_period_start'].notnull().astype(int)

# Foraging speed (inverse of time to approach food)
bat_landings['foraging_speed'] = 1 / bat_landings['bat_landing_to_food']

# Calculate rat duration in seconds (only when rats are present)
bat_landings['rat_duration'] = 0  # Initialize with 0
mask = bat_landings['rat_period_start'].notnull() & bat_landings['rat_period_end'].notnull()
bat_landings.loc[mask, 'rat_duration'] = (
    bat_landings.loc[mask, 'rat_period_end'] - 
    bat_landings.loc[mask, 'rat_period_start']
).dt.total_seconds()

# --- Clean Dataset2: Observation Periods ---
print("Cleaning Observation Periods data...")

# 1. Convert date/time column
obs_periods['time'] = pd.to_datetime(obs_periods['time'], dayfirst=True)

# 2. Create new features
# Rat activity intensity (proportion of time rats were present)
obs_periods['rat_activity_intensity'] = obs_periods['rat_minutes'] / 30

# --- Save Cleaned Data ---
bat_landings.to_csv('cleaned_bat_landings.csv', index=False)
obs_periods.to_csv('cleaned_obs_periods.csv', index=False)

print("✅ Data cleaning complete!")
print(f"Bat Landings: {bat_landings.shape} -> saved as 'cleaned_bat_landings.csv'")
print(f"Observation Periods: {obs_periods.shape} -> saved as 'cleaned_obs_periods.csv'")

# Show quick summary of cleaned data
print("\n--- Cleaned Data Summary ---")
print("Bat Landings - Missing values:")
print(bat_landings.isnull().sum())
print("\nBat Landings - New Features:")
print(bat_landings[['rats_present', 'foraging_speed', 'rat_duration']].describe())