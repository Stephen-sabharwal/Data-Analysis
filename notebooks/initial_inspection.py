# initial_inspection.py
# This is a Python SCRIPT, not a notebook. You run it all at once.

import pandas as pd
import numpy as np

# --- Load the Data ---
print("Loading datasets...")
try:
    bat_landings = pd.read_csv('dataset1.csv')
    obs_periods = pd.read_csv('dataset2.csv')
    print("✅ Datasets loaded successfully!")
except FileNotFoundError as e:
    print(f"❌ Error: {e}")
    print("Please make sure the CSV files are in the same folder as this script.")
    exit()

# --- Function to Inspect a Dataset ---
def inspect_data(df, name):
    """Inspects a dataframe and prints a summary."""
    print(f"\n" + "="*60)
    print(f"INSPECTING: {name}")
    print("="*60)
    
    print(f"Shape (Rows, Columns): {df.shape}")
    
    print("\n--- Column Data Types ---")
    print(df.dtypes)
    
    print("\n--- First 5 Rows ---")
    print(df.head())
    
    print("\n--- Missing Values ---")
    missing = df.isnull().sum()
    if missing.any():
        for col, count in missing.items():
            if count > 0:
                print(f"{col}: {count} missing values")
    else:
        print("No missing values found.")
        
    print("\n--- Basic Statistics for Numerical Columns ---")
    print(df.describe())
    
    print("\n" + "="*60 + "\n")

# --- Run the Inspection ---
inspect_data(bat_landings, "BAT LANDINGS (dataset1.csv)")
inspect_data(obs_periods, "OBSERVATION PERIODS (dataset2.csv)")

print("Inspection complete. Please share the output from this terminal.")