# data_cleaning.py
import pandas as pd
import numpy as np

def load_and_inspect_data(path1, path2):
    """
    Loads the two datasets and performs initial inspection.
    Returns the dataframes and a summary dictionary.
    """
    # Load datasets
    df1 = pd.read_csv(path1)
    df2 = pd.read_csv(path2)
    
    # Initialize a summary dict to store inspection results
    summary = {
        'bat_landings_shape': df1.shape,
        'obs_periods_shape': df2.shape,
        'bat_landings_missing': df1.isnull().sum(),
        'obs_periods_missing': df2.isnull().sum(),
        'bat_landings_dtypes': df1.dtypes,
        'obs_periods_dtypes': df2.dtypes
    }
    
    return df1, df2, summary

def convert_to_datetime(df, columns):
    """
    Converts a list of columns in a dataframe to datetime format.
    """
    df_copy = df.copy()
    for col in columns:
        df_copy[col] = pd.to_datetime(df_copy[col], errors='coerce') # 'coerce' turns invalid parsing to NaT
    return df_copy

def handle_missing_values(df, strategy='drop', columns=None, fill_value=0):
    """
    Handles missing values based on a specified strategy.
    Strategies: 'drop', 'fill'
    """
    df_copy = df.copy()
    if columns is None:
        columns = df_copy.columns
        
    if strategy == 'drop':
        df_copy = df_copy.dropna(subset=columns)
    elif strategy == 'fill':
        for col in columns:
            df_copy[col].fillna(fill_value, inplace=True)
            
    return df_copy

def engineer_features(bat_df):
    """
    Performs feature engineering on the bat landings dataset.
    """
    bat_df_copy = bat_df.copy()
    
    # 1. Create a flag for rat presence
    bat_df_copy['rats_present'] = bat_df_copy['rat_period_start'].notnull().astype(int)
    
    # 2. Create foraging speed (inverse of time to approach food)
    bat_df_copy['foraging_speed'] = 1 / bat_df_copy['bat_landing_to_food']
    
    # 3. Calculate rat duration in seconds
    # Only calculate if both start and end times are available
    mask = bat_df_copy['rat_period_start'].notnull() & bat_df_copy['rat_period_end'].notnull()
    bat_df_copy['rat_duration'] = 0  # Initialize with 0
    bat_df_copy.loc[mask, 'rat_duration'] = (
        bat_df_copy.loc[mask, 'rat_period_end'] - 
        bat_df_copy.loc[mask, 'rat_period_start']
    ).dt.total_seconds()
    
    return bat_df_copy