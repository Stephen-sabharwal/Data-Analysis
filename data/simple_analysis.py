# simple_analysis.py
import pandas as pd
import numpy as np

print("Loading cleaned data for simple analysis...")
bat_landings = pd.read_csv('cleaned_bat_landings.csv')
obs_periods = pd.read_csv('cleaned_obs_periods.csv')

print("✅ Data loaded successfully!")

# --- Basic Analysis for Investigation A ---
print("\n" + "="*50)
print("BASIC ANALYSIS FOR INVESTIGATION A")
print("="*50)

# 1. Summary statistics by risk behavior
print("\n1. Vigilance by Risk Behavior:")
risk_stats = bat_landings.groupby('risk')['bat_landing_to_food'].agg(['mean', 'std', 'count'])
print(risk_stats)

# 2. Success rate by risk behavior
print("\n2. Success Rate by Risk Behavior:")
success_stats = bat_landings.groupby('risk')['reward'].mean()
print(success_stats)

# 3. Correlation between rat arrival time and vigilance
correlation = bat_landings['seconds_after_rat_arrival'].corr(bat_landings['bat_landing_to_food'])
print(f"\n3. Correlation between rat arrival time and vigilance: {correlation:.3f}")

# 4. Vigilance by rat duration (median split)
median_duration = bat_landings['rat_duration'].median()
short_duration = bat_landings[bat_landings['rat_duration'] < median_duration]
long_duration = bat_landings[bat_landings['rat_duration'] >= median_duration]

print(f"\n4. Vigilance by Rat Visit Duration (median = {median_duration:.1f} seconds):")
print(f"   Short visits (< {median_duration:.1f}s): {short_duration['bat_landing_to_food'].mean():.2f} seconds")
print(f"   Long visits (>= {median_duration:.1f}s): {long_duration['bat_landing_to_food'].mean():.2f} seconds")

# 5. Overall patterns from observation periods
print(f"\n5. Overall Activity Patterns:")
print(f"   Total bat landings: {obs_periods['bat_landing_number'].sum()}")
print(f"   Total rat arrivals: {obs_periods['rat_arrival_number'].sum()}")
print(f"   Correlation between bat and rat activity: {obs_periods['bat_landing_number'].corr(obs_periods['rat_arrival_number']):.3f}")

print("\n✅ Simple analysis complete!")