#!/usr/bin/env python
# coding: utf-8

# # An Empirical Comparison of Machine Learning Models for Early Prediction of Unemployment Rates Across Countries
# 
# 
# 

# ## Abstract 

# # Table of Content
# 
# - [Abstract](#Abstract)  
# - [Introduction](#Introduction)  
# - [Background](#Background)  
# - [Research Problem](#Research-Problem)  
# - [Objectives](#Objectives)  
# - [Methodology, Results and Discussion](#Methodology-Results-and-Discussion)
# 1. [Loading Dataset](#Step-1:-Loading-the-Dataset)
# 2. [Data Cleaning](#Step-2:-Data-Cleaning)  
# 3. [Exploratory Data Analytics (EDA)](#Step-3:-Exploratory-Data-Analytics-(EDA))  
# 4. [Pre-treatment for machine learning](#Step-4:-Pre-treatment-for-machine-learning)  
# 5. [Model Building and Evaluation](#Step-5:-Model-Building-and-Evaluation)
# 6. [Conclusion](#Step6:Conclusion)
# 

# ## Introduction 
# 

# ### Background 
# 
# 
# 

# ### Research Problem
# 

# ### Objectives
# 
# 1. To empirically compare the predictive performance of multiple machine learning models in forecasting unemployment rates across countries using standardized evaluation metrics (RMSE, MASE , MAPE and R²).
# 
# >
# 
# 2. To develop, implement, and validate multiple machine learning models for unemployment rate prediction using historical time-series data, while ensuring proper time-aware training and testing procedures.  
# 
# >
# 
# 3. To analyze and describe unemployment rate patterns across 266 countries from 1991 to 2024 using descriptive statistics, trend analysis, volatility measures, and data visualizations to identify temporal and cross-country differences statistics and data visualizations.
#    
# 
# 
# 
# 

# ### Methodology Results and Discussion 
# 

# ## 2. CRISP-DM Phase 1. Data Understanding
# 
# ### 2.1 Environment Setup and Imports

# In[ ]:


# SETUP: Imports and configuration

import warnings
warnings.filterwarnings('ignore')

import gradio as gr
import streamlit as st
import pickle
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split, KFold, cross_val_predict,
    RandomizedSearchCV, GridSearchCV
)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet, Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    mean_absolute_percentage_error
)

from xgboost import XGBRegressor
import shap
import plotly.express as px

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

pd.set_option('display.max_columns', 50)
pd.set_option('display.float_format', '{:.4f}'.format)
plt.rcParams.update({
    'figure.figsize': (12, 6),
    'figure.dpi': 150,
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

print("All libraries imported successfully.")
print(f"Python:   {sys.version.split()[0]}")
print(f"NumPy:    {np.__version__}")
print(f"Pandas:   {pd.__version__}")
print(f"sklearn:  {__import__('sklearn').__version__}")
print(f"XGBoost:  {__import__('xgboost').__version__}")
print(f"SHAP:     {shap.__version__}")


# ### 2.2 Load Dataset

# The dataset comprises the unemployment rates of 266 countries and regions from the year 1991 to 2024. It is from some global database of the World Bank International Labour Organization.It features countries and some regional aggregates. Data is collected on an annual basis and reflects unemployment trends across different economic conditions.
# 
# 

# In[ ]:


# LOAD DATASET
# Load the World Bank ILO unemployment dataset
df_raw = pd.read_csv("Unemployment_Rate_Dataset.csv")

print(f"Raw dataset shape: {df_raw.shape}")
print(f"Columns: {df_raw.columns.tolist()[:10]}...")  # Show first 10
df_raw.head()


# ### 2.3 Data Profiling

# In[ ]:


# DATA PROFILING Identifying the structure of the dataset
# Identify year columns 
# Year columns have purely numeric names (e.g. '1991', '2024').
# We use str.isdigit() to separate them from metadata columns
# like 'Country Name'.  This list is used throughout the entire
# notebook, so we define it once here and reuse it everywhere.

year_cols = [col for col in df_raw.columns if col.isdigit()]

print(f"Year columns detected: {len(year_cols)} "
      f"({year_cols[0]}–{year_cols[-1]})")

# Non-year columns are metadata that describe each row.
# We print them to confirm there are no unexpected columns.
print(f"Non-year columns: "
      f"{[c for c in df_raw.columns if c not in year_cols]}")

# Dataset dimensions
# shape[0] = number of rows (countries/regions)
# shape[1] = number of columns (metadata + years)
print(f"\nDataset dimensions: {df_raw.shape[0]} countries/regions "
      f"× {df_raw.shape[1]} columns")

# Data type summary
# We expect year columns to be float64 (due to NaN) and
# metadata columns to be object (string).
print(f"\nData types:\n{df_raw.dtypes.value_counts()}")

# Missing value count
# Count total NaN cells across all year columns.
# We also express this as a percentage of the total data matrix
# (rows × year columns) to gauge overall completeness.
total_cells = df_raw[year_cols].size
missing_cells = df_raw[year_cols].isnull().sum().sum()
print(f"\nMissing values in year columns: {missing_cells} "
      f"({missing_cells / total_cells * 100:.1f}%)")


# In[ ]:


# MISSINGNESS ANALYSIS

df_raw['Missing_Years'] = df_raw[year_cols].isnull().sum(axis=1)

# Categorise countries by data completeness
all_missing = df_raw[df_raw['Missing_Years'] == len(year_cols)]
partial_missing = df_raw[(df_raw['Missing_Years'] > 0) & (df_raw['Missing_Years'] < len(year_cols))]
complete_data = df_raw[df_raw['Missing_Years'] == 0]

print(f"Countries with ALL data missing:     {len(all_missing)}")
print(f"Countries with PARTIAL data missing:  {len(partial_missing)}")
print(f"Countries with COMPLETE data:         {len(complete_data)}")


# In[ ]:


# Visualise missingness distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(df_raw['Missing_Years'], bins=len(year_cols), edgecolor='black', alpha=0.7)
axes[0].set_xlabel('Number of Missing Years')
axes[0].set_ylabel('Number of Countries')
axes[0].set_title('Distribution of Missing Year Data')
axes[0].axvline(x=len(year_cols), color='red', linestyle='--', label=f'All {len(year_cols)} years missing')
axes[0].legend()

# Missing data heatmap (sample)
sample_countries = df_raw.sample(min(30, len(df_raw)), random_state=RANDOM_STATE)
sns.heatmap(sample_countries[year_cols].isnull().astype(int).T,
            cmap='YlOrRd', cbar_kws={'label': 'Missing (1=Yes)'},
            yticklabels=5, ax=axes[1])
axes[1].set_title('Missingness Heatmap (30 random countries)')
axes[1].set_xlabel('Country Index')
axes[1].set_ylabel('Year')

plt.tight_layout()
plt.savefig("missingness_analysis.png")
plt.show()


# ---
# ## 3. CRISP-DM Phase 2 Data Preparation
# 
# ### 3.1 Handle Missing Data

# In[ ]:


# Step 1: Drop countries with 100% missing year data
df_cleaned = df_raw.dropna(subset=year_cols, how='all').copy()
print(f"After dropping all-missing countries: {df_cleaned.shape[0]} rows")


# In[ ]:


# Step 2: Interpolate partially missing values (linear along time axis)
# Linear interpolation is appropriate for smooth economic time-series
df_cleaned[year_cols] = df_cleaned[year_cols].interpolate(
    method='linear', axis=1, limit_direction='both'
)
remaining_missing = df_cleaned[year_cols].isnull().sum().sum()
print(f"Remaining missing values after interpolation: {remaining_missing}")


# In[ ]:


# Step 3: Drop non-essential columns
#also dropping 'Missing_Years' helper column
cols_to_drop = ['Indicator Name', 'Indicator Code', 'Missing_Years']
cols_to_drop = [c for c in cols_to_drop if c in df_cleaned.columns]
df_cleaned = df_cleaned.drop(columns=cols_to_drop)


# In[ ]:


print(f"Final cleaned shape: {df_cleaned.shape}")
print(f"Columns: {df_cleaned.columns.tolist()[:8]}...")


# ### 3.2 Outlier Detection and Handling

# In[ ]:


# OUTLIER DETECTION (Isolation Forest + Percentile Capping)
# Isolation Forest for multivariate outlier detection

df_no_nan = df_cleaned.dropna(subset=year_cols).copy()
scaler_outlier = StandardScaler()
scaled_data = scaler_outlier.fit_transform(df_no_nan[year_cols])

iso_forest = IsolationForest(contamination=0.05, random_state=RANDOM_STATE)
outlier_labels = iso_forest.fit_predict(scaled_data)

outliers = df_no_nan[outlier_labels == -1]
print(f"Outlier countries detected: {len(outliers)}")
print(f"Outlier country names:\n{outliers['Country Name'].values}")

# Cap outliers at 5th and 95th percentiles
for col in year_cols:
    lower = df_cleaned[col].quantile(0.05)
    upper = df_cleaned[col].quantile(0.95)
    df_cleaned[col] = df_cleaned[col].clip(lower=lower, upper=upper)

print(f"\nPost-capping summary statistics (selected years):")
df_cleaned[['1991', '2000', '2010', '2020', '2024']].describe().round(2)


# ### 3.3 Exploratory Data Analysis (EDA)

# In[ ]:


# EDA PLOT 1: Global Mean Unemployment Trend

df_long = pd.melt(
    df_cleaned,
    id_vars=['Country Name', 'Country Code'],
    value_vars=year_cols,
    var_name='Year',
    value_name='Unemployment Rate'
)
df_long['Year'] = df_long['Year'].astype(int)
df_long['Unemployment Rate'] = pd.to_numeric(df_long['Unemployment Rate'], errors='coerce')

yearly_trend = df_long.groupby('Year')['Unemployment Rate'].agg(['mean', 'median', 'std'])

fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(yearly_trend.index, yearly_trend['mean'], 'b-o', markersize=4, label='Mean')
ax.plot(yearly_trend.index, yearly_trend['median'], 'g--s', markersize=3, label='Median')
ax.fill_between(yearly_trend.index,
                yearly_trend['mean'] - yearly_trend['std'],
                yearly_trend['mean'] + yearly_trend['std'],
                alpha=0.15, color='blue', label='±1 Std Dev')
ax.set_title('Global Unemployment Rate Over Time')
ax.set_xlabel('Year')
ax.set_ylabel('Unemployment Rate (%)')
ax.legend()
ax.grid(True, alpha=0.3)

# Annotate key events
for yr, label in [(2008, '2008\nFinancial Crisis'), (2020, '2020\nCOVID-19')]:
    if yr in yearly_trend.index:
        ax.axvline(x=yr, color='red', linestyle=':', alpha=0.5)
        ax.annotate(label, xy=(yr, yearly_trend.loc[yr, 'mean']),
                   xytext=(yr+1, yearly_trend.loc[yr, 'mean']+1),
                   fontsize=8, ha='left',
                   arrowprops=dict(arrowstyle='->', color='red', lw=0.8))

plt.tight_layout()
plt.savefig("global_unemployment_trend.png")
plt.show()


# In[ ]:


# EDA PLOT 2: Distribution of Unemployment Rates

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histogram with KDE
sns.histplot(df_long['Unemployment Rate'].dropna(), bins=40, kde=True, ax=axes[0])
axes[0].set_title('Distribution of All Unemployment Rates')
axes[0].set_xlabel('Unemployment Rate (%)')

# Box plot over time (sampled years for readability)
sampled_years = list(range(1991, 2025, 3))
df_sampled = df_long[df_long['Year'].isin(sampled_years)]
sns.boxplot(x='Year', y='Unemployment Rate', data=df_sampled, ax=axes[1])
axes[1].set_title('Unemployment Rate Distribution (Every 3 Years)')
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig("distribution_analysis.png")
plt.show()


# In[ ]:


# EDA PLOT 3: Top & Bottom Countries (Most Recent Year)
latest_year = max(df_long['Year'].unique())
df_latest = df_long[df_long['Year'] == latest_year].dropna(subset=['Unemployment Rate'])

top_20 = df_latest.nlargest(20, 'Unemployment Rate')
bottom_20 = df_latest.nsmallest(20, 'Unemployment Rate')

fig, axes = plt.subplots(1, 2, figsize=(16, 8))

axes[0].barh(top_20['Country Name'], top_20['Unemployment Rate'], color='indianred')
axes[0].set_title(f'Top 20 Highest Unemployment Rates ({latest_year})')
axes[0].set_xlabel('Unemployment Rate (%)')
axes[0].invert_yaxis()

axes[1].barh(bottom_20['Country Name'], bottom_20['Unemployment Rate'], color='seagreen')
axes[1].set_title(f'Top 20 Lowest Unemployment Rates ({latest_year})')
axes[1].set_xlabel('Unemployment Rate (%)')
axes[1].invert_yaxis()

plt.tight_layout()
plt.savefig("top_bottom_countries.png")
plt.show()


# In[ ]:


# EDA PLOT 4: Correlation Matrix of Unemployment Rates
corr_matrix = df_cleaned[year_cols].corr()

fig, axes = plt.subplots(1, 2, figsize=(18, 7))

# Full correlation matrix
sns.heatmap(corr_matrix, cmap='RdBu_r', center=0, annot=False,
            cbar_kws={'label': 'Correlation Coefficient'}, ax=axes[0])
axes[0].set_title('Full Correlation Matrix (1991–2024)')

# Crisis years focus
crisis_years = ['2007', '2008', '2009', '2010', '2019', '2020', '2021', '2022']
crisis_years = [y for y in crisis_years if y in year_cols]
crisis_corr = df_cleaned[crisis_years].corr()
sns.heatmap(crisis_corr, cmap='RdBu_r', center=0, annot=True, fmt='.2f',
            cbar_kws={'label': 'Correlation'}, ax=axes[1])
axes[1].set_title('Crisis Years Correlation')

plt.tight_layout()
plt.savefig("correlation_analysis.png")
plt.show()


# In[ ]:


# EDA PLOT 5: Regional Unemployment Trends
selected_regions = [
    'Africa Eastern and Southern',
    'East Asia & Pacific (excluding high income)',
    'Europe & Central Asia',
    'Latin America & Caribbean',
    'Middle East & North Africa',
    'Sub-Saharan Africa',
    'World'
]

# Filter to regions that exist in the dataset
available_regions = [r for r in selected_regions if r in df_cleaned['Country Name'].values]

if available_regions:
    fig, ax = plt.subplots(figsize=(14, 7))
    for region in available_regions:
        row = df_cleaned[df_cleaned['Country Name'] == region]
        if not row.empty:
            values = row[year_cols].values.flatten()
            years = [int(y) for y in year_cols]
            ax.plot(years, values, marker='o', markersize=2, label=region)
    ax.set_title('Regional Unemployment Rate Trends')
    ax.set_xlabel('Year')
    ax.set_ylabel('Unemployment Rate (%)')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("regional_trends.png")
    plt.show()
else:
    print("No matching regions found in dataset.")


# ### 3.4 Feature Engineering

# In[ ]:


# FEATURE ENGINEERING Enhanced Lag Features
# 
# create_enhanced_features() which:
#   - Rolling_Mean:average of the lag window (smoothed trend)
#   - Rolling_Std: volatility over the lag window
#   - YoY_Change:year-over-year change (momentum indicator)
#
# These additional features give models richer information about
# the recent trajectory and variability of unemployment rather
# than just raw historical levels.
#
# The function iterates over each country and each eligible year,
# collecting lag values and computing derived statistics.
# Output is a long-format DataFrame where each row represents
# one (country, year) prediction task.
# 

def create_enhanced_features(df, year_cols, lag_years=3,
                             target_start_year=None):
    """
    Create an enhanced feature set for each country-year observation.

    For each country and each target year, this function collects:
      - Lag features: unemployment rates at (year-1), (year-2), ..., (year-lag_years)
      - Rolling mean: average across the lag window
      - Rolling std:  standard deviation across the lag window
      - YoY change:   difference between (year-1) and (year-2)

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned wide-format DataFrame with 'Country Name',
        'Country Code', and year columns.
    year_cols : list of str
        Column names representing years (e.g. ['1991', '1992', ...]).
    lag_years : int, default=3
        Number of lagged years to use as features.
        E.g., lag_years=3 → use (t-1), (t-2), (t-3).
    target_start_year : int or None
        First year eligible as a prediction target.
        Default is min(year) + lag_years (earliest year with
        enough history to fill all lags).

    Returns
    -------
    pd.DataFrame
        Long-format DataFrame with columns:
        ['Country Name', 'Country Code', 'Year', 'Target',
         'Lag_1', 'Lag_2', ..., 'Rolling_Mean', 'Rolling_Std',
         'YoY_Change']
    """
    # Convert year column names to sorted integers for arithmetic.
    int_years = sorted([int(y) for y in year_cols])

    # Default: first predictable year is min_year + lag_years.
    # E.g., if data starts in 1991 and we use 3 lags, the first
    # target is 1994 (needs 1993, 1992, 1991 as features).
    if target_start_year is None:
        target_start_year = int_years[0] + lag_years

    records = []  # Will hold one dict per valid (country, year) pair

    for _, row in df.iterrows():
        country = row['Country Name']
        country_code = row.get('Country Code', 'UNK')

        # Iterate over each eligible target year.
        for year in range(target_start_year, int_years[-1] + 1):
            # The target is the unemployment rate we want to predict.
            target = row.get(str(year), np.nan)
            if pd.isna(target):
                continue  # Skip years with no ground truth

            # Collect lag values 
            # lag_values[0] = rate at (year-1), [1] = (year-2), etc.
            lag_values = []
            valid = True
            for lag in range(1, lag_years + 1):
                lag_val = row.get(str(year - lag), np.nan)
                if pd.isna(lag_val):
                    valid = False
                    break  # Can't use this year if any lag is missing
                lag_values.append(lag_val)

            if not valid:
                continue  # Skip if insufficient history

            # Build the feature record
            record = {
                'Country Name': country,
                'Country Code': country_code,
                'Year': year,
                'Target': target
            }

            # Individual lag features: Lag_1 = (year-1).
            for i, val in enumerate(lag_values, 1):
                record[f'Lag_{i}'] = val

            # Rolling mean: average unemployment over the lag window.
            # Captures the "level" of unemployment recently.
            record['Rolling_Mean'] = np.mean(lag_values)

            # Rolling std: volatility over the lag window.
            # High std - unstable economy; low std - stable.
            # ddof=0 for population std (we have the entire window).
            record['Rolling_Std'] = (
                np.std(lag_values) if len(lag_values) > 1 else 0.0
            )

            # Year-over-year change: how much did unemployment change
            # from (year-2) to (year-1)?  This captures momentum.
            # Positive - unemployment was rising; negative - falling.
            if len(lag_values) >= 2:
                record['YoY_Change'] = lag_values[0] - lag_values[1]
            else:
                record['YoY_Change'] = 0.0

            records.append(record)

    return pd.DataFrame(records)


# Apply the feature engineering function 
LAG_YEARS = 3  # Use 3 years of history to predict the next year

lagged_df = create_enhanced_features(
    df_cleaned, year_cols, lag_years=LAG_YEARS
)

#  Summary 
print(f"Feature-engineered dataset shape: {lagged_df.shape}")
print(f"Year range: {lagged_df['Year'].min()} – {lagged_df['Year'].max()}")
print(f"Countries:  {lagged_df['Country Name'].nunique()}")
print(f"\nFeature columns: "
      f"{[c for c in lagged_df.columns if c not in ['Country Name', 'Country Code', 'Year', 'Target']]}")

# Display first few rows to verify structure.
lagged_df.head()


# ### 3.5 Encode Categorical Variables & Scale Features

# In[ ]:


# # ENCODING — One-Hot Encode Country Codes
# Country Code is a categorical variable (e.g., 'KEN', 'USA').
# One-hot encoding creates a binary column for each unique
# country code, allowing the model to learn country-specific
# fixed effects (baseline unemployment levels that differ
# across countries).
#
# NB: With many countries, this creates a high-dimensional
# sparse feature matrix.  Tree-based models (RF, XGBoost) handle
# this well; linear models (Elastic Net) use L1 regularisation
# to select the most relevant country effects.

lagged_df = pd.get_dummies(
    lagged_df,
    columns=['Country Code'],  # Column to encode
    prefix='Country'           # Prefix for new column names
)

# Define feature column groups 
# includes newly engineered features
# We include:
#   1. Lag_ columns (raw historical values)
#   2. Rolling_Mean, Rolling_Std (summary statistics)
#   3. YoY_Change (momentum indicator)
#   4. Country_ columns (country fixed effects)
feature_cols = [
    col for col in lagged_df.columns
    if col.startswith('Lag_')
    or col.startswith('Country_')
    or col in ['Rolling_Mean', 'Rolling_Std', 'YoY_Change']
]


#Print feature breakdown
print(f"Total features: {len(feature_cols)}")
print(f"  - Lag features:    {sum(1 for c in feature_cols if c.startswith('Lag_'))}")
print(f"  - Rolling stats:   {sum(1 for c in feature_cols if c.startswith('Rolling'))}")
print(f"  - YoY change:      {sum(1 for c in feature_cols if c.startswith('YoY'))}")
print(f"  - Country dummies: {sum(1 for c in feature_cols if c.startswith('Country_'))}")


# ### 3.6 Temporal Train/Test Split
# 
# **Critical design decision:** We use a **strict temporal split** (train: years < 2020, test: years ≥ 2020) instead of random splitting. This prevents **data leakage** — the model never sees future unemployment rates during training. This mirrors real-world forecasting conditions and is essential for valid evaluation.

# In[ ]:


# # TEMPORAL TRAIN/TEST SPLIT No information leakage

#
# REMOVED: Duplicate split code that appeared in cells 71 and 80
# of the original notebook.  The original also used both random
# and temporal splitting in the same cell, which was confusing.
# This implementation uses ONLY the temporal split.
#
# WHY TEMPORAL SPLIT:
# In time-series forecasting, using a random split would allow
# the model to "peek" at future values during training.
# For example a random split might put year 2022 in training
# and year 2021 in testing,the model would learn patterns
# from 2022 and use them to "predict" 2021, which is cheating.
# A temporal split ensures all training data is strictly BEFORE
# all test data, simulating a real forecasting scenario.
#
# LEAKAGE PREVENTION IN SCALING:
# We call scaler.fit_transform() on X_train (learns mean/std
# from training data only), then scaler.transform() on X_test
# (applies the SAME mean/std without learning from test data).
# The original notebook used fit_transform on BOTH sets, which
# is a subtle but real form of data leakage.

SPLIT_YEAR = 2020  # Everything before 2020 is training; 2020+ is test

# Split on year
train_df = lagged_df[lagged_df['Year'] < SPLIT_YEAR].copy()
test_df = lagged_df[lagged_df['Year'] >= SPLIT_YEAR].copy()

# Extract feature matrices and target vectors
X_train_raw = train_df[feature_cols]  # Unscaled features (for pipelines)
y_train = train_df['Target']          # Target: actual unemployment rate
X_test_raw = test_df[feature_cols]
y_test = test_df['Target']

# Scale features
# StandardScaler transforms each feature to have mean=0 and std=1.
# This is essential for:
#   - Elastic Net (L1/L2 penalties are scale-sensitive)
#   - SVR (RBF kernel computes distances, which are scale-sensitive)
# Tree-based models (RF, XGBoost) don't need scaling, but we
# create scaled versions anyway for consistency.
scaler = StandardScaler()
X_train = pd.DataFrame(
    scaler.fit_transform(X_train_raw),  # Fit AND transform on train
    columns=feature_cols,
    index=X_train_raw.index
)
X_test = pd.DataFrame(
    scaler.transform(X_test_raw),  # Transform ONLY (no fit!) on test
    columns=feature_cols,
    index=X_test_raw.index
)

# Print split summary
print(f"Train set: {X_train.shape[0]:,} samples "
      f"({train_df['Year'].min()}–{train_df['Year'].max()})")
print(f"Test set:  {X_test.shape[0]:,} samples "
      f"({test_df['Year'].min()}–{test_df['Year'].max()})")
print(f"Features:  {X_train.shape[1]}")

# Verify no data leakage
# Check that no row index appears in both train and test sets.
# This is a belt-and-suspenders check — the temporal split should
# guarantee this, but explicit verification catches bugs.
overlap = len(set(train_df.index) & set(test_df.index))
assert overlap == 0, f"LEAKAGE: {overlap} indices overlap!"
print(f"\n No index overlap between train and test sets.")


# In[ ]:


# COMPUTE MASE SCALING FACTOR (Naïve Forecast MAE)
# The Mean Absolute Scaled Error (MASE) measures
# forecast accuracy relative to a naïve baseline.
#
# The naïve forecast simply predicts that next year's unemployment
# = this year's unemployment (a random walk).  MASE < 1 means the
# model beats the naive forecast; MASE > 1 means it's worse.
#
# The scaling factor Q is the mean absolute error of the naïve
# forecast computed IN-SAMPLE (on training data only).
# Q = mean(|y_t - y_{t-1}|) across all country-year pairs in train.

# Sort by country and year so that .shift(1) gives the previous
# year's value for the same country.

train_sorted = train_df.sort_values(['Country Name', 'Year']).copy()

# Create naive forecast: each country's previous year's unemployment.
# .shift(1) within each country group gives the lagged value.
train_sorted['naive_forecast'] = (
    train_sorted.groupby('Country Name')['Target'].shift(1)
)

# Drop rows where the naïve forecast is NaN (first year per country).
train_naive = train_sorted.dropna(subset=['Target', 'naive_forecast'])

# Compute Q: the average absolute naïve forecast error.
Q = np.abs(
    train_naive['Target'] - train_naive['naive_forecast']
).mean()

print(f"MASE scaling factor Q (in-sample naïve MAE on "
      f"years < {SPLIT_YEAR}): {Q:.4f}")


# ## 4. CRISP-DM Phase 3 Modeling
# 
# ### 4.1 Evaluation Metrics

# In[ ]:


# UNIFIED EVALUATION FUNCTION
# REMOVED: Two duplicate evaluate_model() definitions from the
# original notebook (cells 86 and 103), which had different
# return formats and caused confusion.
#
# This single function computes ALL five metrics in one call:
#   - RMSE: Root Mean Squared Error (penalises large errors)
#   - MAE:  Mean Absolute Error (robust to outliers)
#   - R²:   Coefficient of Determination (variance explained)
#   - MAPE: Mean Absolute Percentage Error (relative accuracy)
#   - MASE: Mean Absolute Scaled Error (vs naïve baseline)
#
# Returns a dict that can be directly appended to a results list
# and converted to a comparison DataFrame.

def evaluate_model(y_true, y_pred, model_name, Q=Q):
    """
    Compute all evaluation metrics for a regression model.

    Parameters
    ----------
    y_true : array-like
        Ground truth target values.
    y_pred : array-like
        Model's predicted values.
    model_name : str
        Human-readable name for display.
    Q : float
        MASE denominator — the in-sample naïve forecast MAE.
        Passed as a default argument bound to the global Q.

    Returns
    -------
    dict
        Keys: 'Model', 'RMSE', 'MAE', 'R2', 'MAPE (%)', 'MASE'.
    """
    # RMSE: sqrt(mean of squared errors).
    # Gives more weight to large errors than MAE.
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    # MAE: mean of absolute errors.
    # More robust to outliers than RMSE.
    mae = mean_absolute_error(y_true, y_pred)

    # R²: 1 - (SS_res / SS_tot).
    # R²=1 means perfect prediction; R²=0 means the model is no
    # better than predicting the mean; R²<0 means worse than mean.
    r2 = r2_score(y_true, y_pred)

    # MAPE: mean of |error / true value| × 100.
    # Expressed as a percentage; useful for comparing across scales.
    # sklearn returns a fraction, so we multiply by 100.
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100

    # MASE: MAE divided by the naive forecast's MAE.
    # MASE < 1 - better than naive; MASE > 1 - worse than naive.
    mase = mae / Q if Q > 0 else np.nan

    # Print results in a formatted block.
    print(f"  {model_name}:")
    print(f"    RMSE:     {rmse:.4f}")
    print(f"    MAE:      {mae:.4f}")
    print(f"    R²:       {r2:.4f}")
    print(f"    MAPE:     {mape:.2f}%")
    print(f"    MASE:     {mase:.4f}")

    return {
        'Model': model_name,
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2,
        'MAPE (%)': mape,
        'MASE': mase
    }

print("Evaluation function defined.")


# ### 4.2 Base Learner Training (Level-0)
# 
# Each base learner is trained independently with hyperparameter tuning via cross-validation on the training set only.
# 
# #### 4.2.1 Elastic Net (Linear Baseline)

# In[ ]:


# BASE LEARNER 1: ELASTIC NET
# Elastic Net combines L1 (Lasso) and L2 (Ridge) regularisation:
#   Loss = MSE + alpha * (l1_ratio * |w| + (1-l1_ratio) * w²)
#
# - alpha controls overall regularisation strength.
# - l1_ratio=1 -pure Lasso (feature selection via sparsity).
# - l1_ratio=0 -pure Ridge (shrinkage without zeroing coeffs).
# - l1_ratio between 0 and 1 -hybrid (our case).
#
# WHY ELASTIC NET (not plain Linear Regression):
# - The original notebook included both, but Linear Regression
#   is just Elastic Net with alpha=0.  Having both is redundant.
# - Elastic Net handles multicollinearity (country dummies are
#   correlated) and performs implicit feature selection.
# - max_iter=10000 ensures convergence on high-dimensional data.
#
# PIPELINE DESIGN:
# We wrap the model in a Pipeline with StandardScaler because
# the L1/L2 penalties are scale-sensitive.  The pipeline ensures
# that scaling is fitted ONLY on training folds during CV,
# preventing leakage.

print("Training Elastic Net with Grid Search")


# Build a pipeline: (1) scale features, (2) fit Elastic Net.
elastic_pipe = Pipeline([
    ('scaler', StandardScaler()),      # Z-score normalisation
    ('elasticnet', ElasticNet(
        max_iter=10000,                # High iteration limit for convergence
        random_state=RANDOM_STATE      # Reproducibility
    ))
])

# Hyperparameter grid:
#   alpha: regularisation strength (higher - simpler model)
#   l1_ratio: balance between L1 and L2 (higher - more sparsity)
elastic_param_grid = {
    'elasticnet__alpha': [0.001, 0.01, 0.1, 1.0, 10.0],
    'elasticnet__l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
}

# GridSearchCV: exhaustive search over all alpha × l1_ratio combos.
# cv=5: 5-fold cross-validation on the training set.
# scoring='neg_root_mean_squared_error': sklearn negates the score
#   so that higher is better (convention for maximisation).
#   The best model has the LEAST negative score (smallest RMSE).
# n_jobs=1: serial execution to avoid a Windows/Python 3.13 joblib
#   bug where the multiprocessing backend tries to import the
#   Unix-only `_posixsubprocess` module. The grid is small
#   (5 × 6 × 5 = 150 fits) so serial runs quickly anyway.
elastic_grid = GridSearchCV(
    elastic_pipe,
    elastic_param_grid,
    cv=5,
    scoring='neg_root_mean_squared_error',
    n_jobs=1,
    verbose=1
)

# Note: We pass X_train_raw (unscaled) because the pipeline
# includes its own scaler.  Passing pre-scaled data would cause
# double scaling, which distorts the regularisation.
elastic_grid.fit(X_train_raw, y_train)

# Extract the best model (pipeline with optimal hyperparameters).
elastic_best = elastic_grid.best_estimator_

print(f"\n Best parameters: {elastic_grid.best_params_}")
# Negate the score to get the actual RMSE value.
print(f"Best CV RMSE: {-elastic_grid.best_score_:.4f}")

# Predict on the held-out test set.
elastic_pred = elastic_best.predict(X_test_raw)

# Evaluate and store results.
print("\n Elastic Net Test Performance")
elastic_results = evaluate_model(y_test, elastic_pred, "Elastic Net")


# #### 4.2.2 Random Forest (Bagged Trees)

# In[ ]:


# BASE LEARNER 2: RANDOM FOREST

# Random Forest builds many independent decision trees on
# bootstrap samples (random subsets with replacement) of the
# training data and averages their predictions.
#
# KEY PROPERTIES:
# - Bagging reduces variance - less overfitting than single tree
# - Each tree sees a random subset of features at each split
#   (max_features), which decorrelates the trees
# - Robust to outliers and noisy features
# - Provides Gini-based feature importance for free
#
# HYPERPARAMETERS:
# - n_estimators: number of trees (more - lower variance, but
#   diminishing returns after ~300)
# - max_depth: maximum tree depth (None=grow until pure leaves;
#   lower values reduce overfitting)
# - min_samples_split: min samples needed to split a node
# - min_samples_leaf: min samples in a leaf node
# - max_features: fraction/method of features to consider at
#   each split ('sqrt' = sqrt(n_features))
#
# WHY RANDOMIZED SEARCH (not Grid Search):
# The hyperparameter space has 4×4×3×3×3 = 432 combinations.
# Testing all 432 with 5-fold CV would require 2160 model fits.
# RandomizedSearchCV samples 50 random combinations (n_iter=50),
# which covers the space efficiently and runs ~10× faster.
print("Training Random Forest with Randomized Search")

# Pipeline with scaler (optional for trees-included for
# consistency with the stacking framework).
rf_pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('rf', RandomForestRegressor(
        random_state=RANDOM_STATE,
        n_jobs=-1  # Use all CPU cores for parallel tree building
    ))
])

# Hyperparameter search space.
# Each key uses the 'stepname__paramname' format required by
# Pipeline-based search.
rf_param_grid = {
    'rf__n_estimators': [100, 200, 300, 500],     # Number of trees
    'rf__max_depth': [None, 10, 20, 30],           # Tree depth limit
    'rf__min_samples_split': [2, 5, 10],           # Min samples to split
    'rf__min_samples_leaf': [1, 2, 4],             # Min samples per leaf
    'rf__max_features': ['sqrt', 'log2', 0.5]      # Feature subset method
}

# RandomizedSearchCV: samples 50 random hyperparameter combos.
rf_search = RandomizedSearchCV(
    rf_pipe,
    rf_param_grid,
    n_iter=50,                                  # Number of random combos
    cv=5,                                       # 5-fold cross-validation
    scoring='neg_root_mean_squared_error',
    n_jobs=-1,
    verbose=1,
    random_state=RANDOM_STATE                   # Reproducible sampling
)

rf_search.fit(X_train_raw, y_train)
rf_best = rf_search.best_estimator_

print(f"\nBest parameters: {rf_search.best_params_}")
print(f"Best CV RMSE: {-rf_search.best_score_:.4f}")

# Test set prediction and evaluation.
rf_pred = rf_best.predict(X_test_raw)
print("\n Random Forest Test Performance ")
rf_results = evaluate_model(y_test, rf_pred, "Random Forest")


# #### 4.2.3 XGBoost (Boosted Trees)

# In[ ]:


# BASE LEARNER 3: XGBOOST (eXtreme Gradient Boosting)
# XGBoost builds trees SEQUENTIALLY: each new tree focuses on
# correcting the errors of the previous ensemble.
#
# KEY DIFFERENCES FROM RANDOM FOREST:
# - Boosting (sequential) vs Bagging (parallel)
# - Each tree is shallow (max_depth=4-8) vs deep RF trees
# - Uses gradient descent to minimise the loss function
# - Has built-in L1 (reg_alpha) and L2 (reg_lambda) regularisation
# - subsample and colsample_bytree add randomness to reduce
#   overfitting (similar to RF's max_features)
#
# HYPERPARAMETERS:
# - n_estimators: number of boosting rounds
# - learning_rate: step size for each round (lower → slower
#   learning → needs more rounds → better generalisation)
# - max_depth: depth of each tree (shallow trees = weak learners)
# - min_child_weight: min sum of instance weight in a child node
# - subsample: fraction of training samples per tree
# - colsample_bytree: fraction of features per tree
# - reg_alpha: L1 regularisation on leaf weights
# - reg_lambda: L2 regularisation on leaf weights
#
# WHY XGBOOST ALONGSIDE RANDOM FOREST?
# They are complementary: RF reduces variance via bagging,
# XGBoost reduces bias via boosting. Their errors are often
# uncorrelated, making them ideal partners in a stacking ensemble.

print("Training XGBoost with Randomized Search")

# XGBoost doesn't need feature scaling (it uses tree-based splits),
# but we wrap it in a Pipeline for consistent API with other models.
xgb_pipe = Pipeline([
    ('xgb', XGBRegressor(
        random_state=RANDOM_STATE,
        objective='reg:squarederror',  # Regression with squared error loss
        n_jobs=-1
    ))
])

# Broad hyperparameter search space.
xgb_param_grid = {
    'xgb__n_estimators': [300, 500, 800, 1000],
    'xgb__learning_rate': [0.01, 0.03, 0.05, 0.1],
    'xgb__max_depth': [4, 6, 8, 10],
    'xgb__min_child_weight': [1, 3, 5],
    'xgb__subsample': [0.7, 0.8, 0.9],
    'xgb__colsample_bytree': [0.7, 0.8, 0.9],
    'xgb__reg_alpha': [0, 0.1, 1.0],       # L1 regularisation
    'xgb__reg_lambda': [1.0, 5.0, 10.0]    # L2 regularisation
}

# 60 random combinations × 5 folds = 300 model fits.
xgb_search = RandomizedSearchCV(
    xgb_pipe,
    xgb_param_grid,
    n_iter=60,
    cv=5,
    scoring='neg_root_mean_squared_error',
    n_jobs=-1,
    verbose=1,
    random_state=RANDOM_STATE
)

xgb_search.fit(X_train_raw, y_train)
xgb_best = xgb_search.best_estimator_

print(f"\nBest parameters: {xgb_search.best_params_}")
print(f"Best CV RMSE: {-xgb_search.best_score_:.4f}")

# Test set prediction and evaluation.
xgb_pred = xgb_best.predict(X_test_raw)
print("\n XGBoost Test Performance")
xgb_results = evaluate_model(y_test, xgb_pred, "XGBoost")


# #### 4.2.4 SVR with RBF Kernel-Support Vector Regression (SVR) with a Radial Basis Function (RBF)
# 

# In[ ]:


# BASE LEARNER 4: SVR (Support Vector Regression with RBF Kernel)

#
# REPLACED: Linear Regression from the original notebook.
# Linear Regression is a special case of Elastic Net with alpha=0,
# so having both provided no additional diversity for stacking.
# SVR with an RBF kernel introduces a fundamentally different
# model family (kernel-based) that the other base learners don't
# cover.
#
# HOW SVR WORKS:
# SVR fits a tube of width (epsilon) around the data.
# Points inside the tube incur zero loss; points outside are
# penalised proportionally to their distance from the tube.
# The RBF (Radial Basis Function) kernel maps the original
# features into a high-dimensional space where nonlinear
# relationships become linear.
#
# HYPERPARAMETERS:
# - C: regularisation parameter.  Higher C - fit training data
#   more tightly (may overfit).  Lower C - more regularisation.
# - epsilon: width of the no-penalty tube.  Larger ε - more
#   tolerance for small errors - simpler model.
# - gamma: RBF kernel width.  'scale' = 1/(n_features * var(X)).
#   Higher gamma - more complex (wiggly) decision boundary.
#
# WHY SVR FOR STACKING:
# Its predictions are generated by a fundamentally different
# mechanism (kernel trick + support vectors) compared to trees
# or linear models.  Low correlation with other base learners'
# predictions makes it an ideal stacking partner — the meta-
# learner benefits most when base learners disagree on different
# subsets of the data.
#
# PIPELINE DESIGN:
# SVR is VERY sensitive to feature scale (the RBF kernel computes
# distances), so the StandardScaler in the pipeline is essential.

print("Training SVR (RBF) with Grid Search")

svr_pipe = Pipeline([
    ('scaler', StandardScaler()),      # Critical: RBF kernel is scale-sensitive
    ('svr', SVR(kernel='rbf'))         # Radial Basis Function kernel
])

# Hyperparameter grid.
# The grid is smaller than for tree-based models because SVR
# training is O(n²) to O(n³) in sample size, making each fit
# slower.  We use GridSearchCV (exhaustive) here because the
# grid has only 4×4×4 = 64 combinations.
svr_param_grid = {
    'svr__C': [0.1, 1.0, 10.0, 100.0],            # Regularisation
    'svr__epsilon': [0.01, 0.05, 0.1, 0.5],        # Tube width
    'svr__gamma': ['scale', 'auto', 0.01, 0.1]     # Kernel width
}

svr_grid = GridSearchCV(
    svr_pipe,
    svr_param_grid,
    cv=5,
    scoring='neg_root_mean_squared_error',
    n_jobs=-1,
    verbose=1
)

svr_grid.fit(X_train_raw, y_train)
svr_best = svr_grid.best_estimator_

print(f"\nBest parameters: {svr_grid.best_params_}")
print(f"Best CV RMSE: {-svr_grid.best_score_:.4f}")

# Test set prediction and evaluation.
svr_pred = svr_best.predict(X_test_raw)
print("\nSVR (RBF) Test Performance")
svr_results = evaluate_model(y_test, svr_pred, "SVR (RBF)")


# ### 4.3 Stacked Generalization (Level-1 Meta-Learner)
# 
# The stacking architecture works as follows:
# 
# 1. **Out-of-fold (OOF) predictions**: Each base learner generates predictions for training samples it was NOT trained on, using K-fold cross-validation
# 2. **Meta-feature matrix**: The OOF predictions from all 4 base learners form new features
# 3. **Meta-learner training**: A Ridge Regression model learns the optimal combination weights
# 4. **Test prediction**: Each base learner predicts on the test set; the meta-learner combines these
# 
# **Key guarantee against leakage**: OOF predictions ensure the meta-learner never trains on data that any base learner has seen during training.
# 
# 

# In[ ]:


# STACKED GENERALIZATION OUT-OF-FOLD PREDICTIONS

#
# WHAT IS STACKING?
# Stacking is an ensemble method where multiple
# models (base learners) generate predictions and a higher-level
# model (meta-learner) learns to combine those predictions.
#
# WHY OUT-OF-FOLD (OOF) PREDICTIONS?
# If we trained all base learners on the full training set and
# then used their training-set predictions as meta-features, the
# meta-learner would overfit — it would learn to trust whichever
# base learner memorised the training data best.
#
# Instead, we use K-fold cross-validation to generate predictions
# where each training sample's prediction comes from a model that
# was NOT trained on that sample.  This is the same principle as
# cross-validation, applied to generate features rather than
# evaluate performance.
#
# PROCESS (for each base learner):
#   For fold k = 1, ..., K:
#     1. Train the model on all folds EXCEPT fold k
#     2. Predict on fold k (these samples were held out)
#   3. Concatenate predictions from all folds - OOF predictions
#      (one prediction per training sample, none from a model
#       that saw that sample during training)
#
# cross_val_predict() does this automatically.


print("Generating Out-of-Fold Predictions for Stacking")


# Collect all base learners in a dictionary.
# The keys become column names in the meta-feature matrix.
base_learners = {
    'ElasticNet': elastic_best,
    'RandomForest': rf_best,
    'XGBoost': xgb_best,
    'SVR': svr_best
}

# Define the K-fold splitter.
# shuffle=True randomises fold assignment (otherwise it follows
# the original row order, which is alphabetical by country).
# random_state ensures the same folds every run.
kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# Generate OOF predictions for each base learner 
oof_predictions = {}   # Will hold OOF predictions on training data
test_predictions = {}  # Will hold predictions on test data

for name, model in base_learners.items():
    print(f"\n  Generating OOF predictions for {name}...")

    # cross_val_predict: for each fold, trains the model on the
    # other folds and predicts on the held-out fold.
    # Returns an array of predictions aligned with X_train_raw.
    oof_pred = cross_val_predict(
        model, X_train_raw, y_train,
        cv=kf,      # Same fold structure for all models
        n_jobs=-1   # Parallel fold evaluation
    )
    oof_predictions[name] = oof_pred

    # Test set predictions: the model has already been fitted on
    # the FULL training set during hyperparameter search.
    # We reuse those predictions.
    test_pred = model.predict(X_test_raw)
    test_predictions[name] = test_pred

    # Report OOF performance — this is a more honest estimate
    # of generalisation than training-set performance.
    oof_rmse = np.sqrt(mean_squared_error(y_train, oof_pred))
    print(f"    OOF RMSE: {oof_rmse:.4f}")

# Build meta-feature matrices 
# Each column is one base learner's predictions.
# Each row corresponds to a training sample (for meta_X_train)
# or a test sample (for meta_X_test).
meta_X_train = pd.DataFrame(oof_predictions, index=X_train_raw.index)
meta_X_test = pd.DataFrame(test_predictions, index=X_test_raw.index)

print(f"\nMeta-feature matrix (train): {meta_X_train.shape}")
print(f"Meta-feature matrix (test):  {meta_X_test.shape}")

# Correlation between base learner OOF predictions
# Lower correlation → more diverse base learners - better stacking.
# If all base learners make the same predictions, the meta-learner
# has nothing to learn from combining them.
print(f"\nCorrelation between base learner OOF predictions:")
print(meta_X_train.corr().round(3))


# In[ ]:


# META-LEARNER: RIDGE REGRESSION
#
# WHY RIDGE REGRESSION AS META-LEARNER?
#
# 1. SIMPLICITY: The meta-learner receives only 4 features
#    (one per base learner). A simple linear model is sufficient
#    to learn the optimal combination weights.Using a complex
#    model here (e.g., another XGBoost) risks overfitting to the
#    4-dimensional meta-feature space.
#
# 2. L2 REGULARISATION: Ridge's L2 penalty prevents the meta-
#    learner from assigning extreme weights to any single base
#    learner. This is important because base learner predictions
#    are correlated (they all predict unemployment), and Ridge
#    handles multicollinearity gracefully.
#
# 3. INTERPRETABILITY: Ridge coefficients directly tell us how
#    much each base learner contributes to the final prediction.
#    A coefficient of 0.6 for XGBoost and 0.3 for RF means the
#    ensemble trusts XGBoost twice as much as RF.
#
# 4. NO OVERFITTING RISK:With only 4 features and thousands
#    of training samples, there's no danger of overfitting.
#    Ridge regularisation is a safety net.
#
# HYPERPARAMETER:
# - alpha: L2 regularisation strength.We search over a wide
#   range (0.001 to 100) using 5-fold CV on the meta-features.

print("Training Meta-Learner (Ridge Regression)")


# Grid search for optimal Ridge alpha.
meta_param_grid = {
    'alpha': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
}

meta_search = GridSearchCV(
    Ridge(random_state=RANDOM_STATE),
    meta_param_grid,
    cv=5,
    scoring='neg_root_mean_squared_error',
    n_jobs=-1
)

# Train on meta-features (OOF predictions from base learners).
meta_search.fit(meta_X_train, y_train)
meta_learner = meta_search.best_estimator_

print(f"Best Ridge alpha: {meta_search.best_params_}")
print(f"Best CV RMSE: {-meta_search.best_score_:.4f}")

# Display learned weights 
# These coefficients show how the meta-learner weighs each
# base learner's contribution to the final prediction.
print(f"\nMeta-learner coefficients (base learner weights):")
for name, coef in zip(meta_X_train.columns, meta_learner.coef_):
    print(f"    {name}: {coef:.4f}")
print(f"    Intercept: {meta_learner.intercept_:.4f}")

# Final stacked prediction on test set 
# Flow: test data → each base learner predicts → meta-learner
# combines the 4 predictions into one final prediction.
stacked_pred = meta_learner.predict(meta_X_test)

print("\n--- Stacked Ensemble Test Performance ---")
stacked_results = evaluate_model(y_test, stacked_pred,
                                 "Stacked Ensemble")


# ---
# ## 5. CRISP-DM Phase 4 - Evaluation
# 
# ### 5.1 Model Comparison Summary

# In[ ]:


# COMPREHENSIVE MODEL COMPARISON TABLE

#
# Collect results from all 5 models (4 base + 1 stacked) into
# a single DataFrame for side-by-side comparison.
# Sort by RMSE (ascending) so the best model appears first.

all_results = [
    elastic_results,   # Elastic Net (linear)
    rf_results,        # Random Forest (bagged trees)
    xgb_results,       # XGBoost (boosted trees)
    svr_results,       # SVR (kernel method)
    stacked_results    # Stacked ensemble (meta-learner)
]

# Create a comparison DataFrame.
summary_df = pd.DataFrame(all_results)

# Reorder columns for logical presentation:
# Model name first, then metrics from most to least commonly used.
summary_df = summary_df[['Model', 'RMSE', 'MAE', 'R2',
                          'MAPE (%)', 'MASE']]

# Sort by RMSE (lower is better).
summary_df = summary_df.sort_values('RMSE')


print("MODEL COMPARISON SUMMARY")
print("(Lower RMSE/MAE/MAPE/MASE = better | Higher R² = better)")

print(summary_df.to_string(index=False, float_format='{:.4f}'.format))

# Identify the best model automatically.
best_model = summary_df.iloc[0]['Model']
best_rmse = summary_df.iloc[0]['RMSE']
print(f"\  Best model: {best_model} (RMSE = {best_rmse:.4f})")


# ### 5.2 Visual Evaluation-Actual vs. Predicted

# In[ ]:


# ACTUAL VS PREDICTED SCATTER PLOTS (All 5 Models)

#
# Each subplot shows actual (x-axis) vs predicted (y-axis)
# unemployment rates.  Points on the red dashed diagonal line
# represent perfect predictions.  Points above the line are
# over-predictions; points below are under-predictions.
#
# We annotate each subplot with R² and RMSE so the reader can
# quickly compare models without referring back to the table.

# Collect all predictions in a dictionary for iteration.
all_predictions = {
    'Elastic Net': elastic_pred,
    'Random Forest': rf_pred,
    'XGBoost': xgb_pred,
    'SVR (RBF)': svr_pred,
    'Stacked Ensemble': stacked_pred
}

# Create a 2×3 grid of subplots (5 models + 1 empty).
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
axes = axes.flatten()  # Flatten 2D array to 1D for easy indexing

# Distinct colours for each model.
colors = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0', '#F44336']

for idx, (name, pred) in enumerate(all_predictions.items()):
    ax = axes[idx]

    # Scatter plot: each point is one test-set observation.
    # alpha=0.3 makes overlapping points visible.
    # s=10 keeps point sizes small for dense data.
    ax.scatter(y_test, pred, alpha=0.3, s=10, color=colors[idx])

    # Perfect prediction line (y = x).
    min_val = min(y_test.min(), pred.min())
    max_val = max(y_test.max(), pred.max())
    ax.plot([min_val, max_val], [min_val, max_val],
            'r--', lw=1.5, label='Perfect')

    # Annotate with R squared and RMSE in a text box.
    r2 = r2_score(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    ax.text(0.05, 0.92,
            f'R² = {r2:.4f}\nRMSE = {rmse:.4f}',
            transform=ax.transAxes,  # Position relative to axes (0-1)
            fontsize=9,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    ax.set_title(name, fontweight='bold')
    ax.set_xlabel('Actual')
    ax.set_ylabel('Predicted')
    ax.grid(True, alpha=0.2)

# Hide the 6th (empty) subplot.
axes[-1].axis('off')

plt.suptitle('Actual vs Predicted Unemployment Rates:All Models',
             fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig("actual_vs_predicted_all_models.png")
plt.show()


# ### 5.3 Residual Analysis

# In[ ]:


# RESIDUAL PLOTS (All 5 Models)
#
# Residuals = actual - predicted.
# A good model has residuals that are:
#   1. Centred around zero (no systematic bias)
#   2. Uniformly scattered (homoscedasticity)
#   3. No visible patterns (independence)
#
# If residuals fan out as predicted values increase, the model
# has heteroscedastic errors-it's less accurate for higher
# unemployment rates.If residuals show a curve the model
# has systematic bias that a nonlinear correction could fix.

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
axes = axes.flatten()

for idx, (name, pred) in enumerate(all_predictions.items()):
    ax = axes[idx]

    # Compute residuals: positive = model under-predicted,
    # negative = model over-predicted.
    residuals = y_test.values - pred

    # Scatter: predicted values (x) vs residuals (y).
    ax.scatter(pred, residuals, alpha=0.3, s=10, color=colors[idx])

    # Horizontal line at zero-perfect residuals would all lie here.
    ax.axhline(y=0, color='red', linestyle='--', lw=1)

    ax.set_title(f'{name} Residuals')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Residual (Actual − Predicted)')
    ax.grid(True, alpha=0.2)

    # Annotate with residual mean and standard deviation.
    # Mean near zero → no bias. Small std-precise predictions.
    ax.text(0.05, 0.92,
            f'Mean: {residuals.mean():.3f}\n'
            f'Std: {residuals.std():.3f}',
            transform=ax.transAxes, fontsize=8,
            bbox=dict(boxstyle='round', facecolor='lightyellow',
                      alpha=0.5))

# Hide the 6th (empty) subplot.
axes[-1].axis('off')

plt.suptitle('Residual Plots:All Models', fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig("residual_analysis.png")
plt.show()


# ### 5.4 Metric Comparison Bar Chart

# In[ ]:


# METRIC COMPARISON BAR CHART

#
# Horizontal bar charts comparing all models across 4 metrics.
# The best model (lowest RMSE) is highlighted in red; all others
# are in light blue.This provides a quick visual summary
# complementing the numerical table above.

fig, axes = plt.subplots(1, 4, figsize=(20, 5))

# Metrics to display and their human-readable labels.
# Arrows indicate whether lower (↓) or higher (↑) is better.
metrics = ['RMSE', 'MAE', 'R2', 'MAPE (%)']
metric_labels = ['RMSE (↓)', 'MAE (↓)', 'R² (↑)', 'MAPE % (↓)']

for ax, metric, label in zip(axes, metrics, metric_labels):
    # Extract metric values indexed by model name.
    values = summary_df.set_index('Model')[metric]

    # Colour the best model (first row after sorting) in red.
    bar_colors = [
        '#F44336' if m == best_model else '#90CAF9'
        for m in values.index
    ]

    bars = ax.barh(values.index, values.values,
                   color=bar_colors, edgecolor='black', linewidth=0.5)
    ax.set_title(label, fontweight='bold')
    ax.set_xlabel(metric)

    # Add numeric labels at the end of each bar.
    for bar, val in zip(bars, values.values):
        ax.text(
            bar.get_width() + 0.01 * max(values.values),  # Offset
            bar.get_y() + bar.get_height() / 2,           # Centre
            f'{val:.3f}', va='center', fontsize=8
        )

plt.suptitle('Model Performance Comparison', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig("metric_comparison.png")
plt.show()


# ### 5.5 Interpretability-SHAP Analysis
# 
# SHAP (SHapley Additive exPlanations) provides a unified measure of feature importance based on cooperative game theory. We apply SHAP to the XGBoost base learner (the most expressive individual model) and the stacked ensemble.

# In[ ]:


# SHAP ANALYSIS XGBOOST FEATURE IMPORTANCE

#
# SHAP (Lundberg & Lee, 2017) computes the marginal contribution
# of each feature to each individual prediction using Shapley
# values from cooperative game theory.
#
# Unlike Gini importance (used by Random Forest),SHAP values:
#   - Are CONSISTENT: if a feature's true contribution increases,
#     its SHAP value never decreases
#   - Are ADDITIVE: sum(SHAP values) + base value = prediction
#   - Capture INTERACTIONS: a feature's importance accounts for
#     its interactions with other features
#
# TreeExplainer is an exact, efficient SHAP algorithm designed
# specifically for tree-based models (O(TLD²) per sample, where
# T=trees, L=leaves, D=depth).
#
# We use a random sample of 500 test observations to keep
# computation time reasonable while providing a representative
# importance distribution.

print("Computing SHAP values for XGBoost...")

# Extract the XGBoost model from the pipeline.
# If xgb_best is a Pipeline, we access the 'xgb' step.
# If it's already a bare model, we use it directly.
xgb_model = (xgb_best.named_steps['xgb']
             if hasattr(xgb_best, 'named_steps')
             else xgb_best)

# Sample test data for SHAP computation (full dataset is slow).
shap_sample_size = min(500, X_test_raw.shape[0])
X_shap = X_test_raw.sample(shap_sample_size,
                           random_state=RANDOM_STATE)

# Create the SHAP explainer for tree models.
# TreeExplainer uses the internal tree structure to compute
# exact SHAP values efficiently.
explainer = shap.TreeExplainer(xgb_model)

# Compute SHAP values: a matrix of shape (n_samples, n_features).
# shap_values[i, j] = contribution of feature j to prediction i.
shap_values = explainer.shap_values(X_shap)

# --- SHAP Beeswarm (Summary) Plot ---
# Each dot is one sample.  x-axis = SHAP value (positive pushes
# prediction up, negative pushes it down).  Colour = feature value
# (red = high, blue = low).  Density = how often that SHAP value
# occurs.
plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values, X_shap, max_display=20, show=False)
plt.title('SHAP Feature Importance — XGBoost')
plt.tight_layout()
plt.savefig("shap_summary_xgboost.png")
plt.show()


# In[ ]:


# SHAP BAR PLOT Mean Absolute SHAP Values

#
# This bar plot shows the average MAGNITUDE of each feature's
# SHAP value across all samples,ignoring direction (positive
# or negative).It answers: "On average, how much does this
# feature move predictions away from the base value?"
#
# The beeswarm plot above shows direction + distribution;
# this bar plot gives a cleaner ranking for feature selection.

plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_shap,
                  plot_type='bar',     # Bar chart instead of beeswarm
                  max_display=20,      # Show top 20 features
                  show=False)
plt.title('Mean |SHAP Value| — XGBoost Feature Importance')
plt.tight_layout()
plt.savefig("shap_bar_xgboost.png")
plt.show()


# In[ ]:


# SHAP DEPENDENCE PLOT Top Feature

#
# The dependence plot shows how one feature's value (x-axis)
# relates to its SHAP contribution (y-axis).  Each dot is one
# test sample.  The colour represents the value of the most
# strongly interacting feature (automatically detected by SHAP).
#
# This is analogous to a Partial Dependence Plot (PDP) but more
# informative because:
#   1. It shows the ACTUAL distribution of feature values
#   2. It reveals interactions (via the colour variable)
#   3. Each dot is a real observation not a grid point

# Identify the feature with the highest mean absolute SHAP value.
mean_shap = np.abs(shap_values).mean(axis=0)
top_feature_idx = np.argmax(mean_shap)
top_feature_name = X_shap.columns[top_feature_idx]
print(f"Top feature by SHAP importance: {top_feature_name}")

plt.figure(figsize=(10, 6))
shap.dependence_plot(
    top_feature_idx,    # Index of the feature to plot
    shap_values,        # SHAP values matrix
    X_shap,             # Feature values (for x-axis and colour)
    show=False
)
plt.title(f'SHAP Dependence Plot — {top_feature_name}')
plt.tight_layout()
plt.savefig("shap_dependence_top_feature.png")
plt.show()


# ### 5.6 Feature Importance-Random Forest

# In[ ]:


# RANDOM FOREST FEATURE IMPORTANCE (Gini/MDI)

#
# Random Forest provides built-in feature importance via
# Mean Decrease in Impurity (MDI, also called Gini importance).
# For each feature, it measures the total reduction in MSE
# (for regression) across all splits in all trees that use
# that feature.
#
# LIMITATIONS OF GINI IMPORTANCE:
# - Biased towards high-cardinality features (country dummies)
# - Doesn't account for feature interactions the same way SHAP does
# - Doesn't show the DIRECTION of the relationship
#
# That's why we present both Gini importance (here) and SHAP
# (above)-they are complementary perspectives.

# Extract the Random Forest model from the pipeline.
rf_model = (rf_best.named_steps['rf']
            if hasattr(rf_best, 'named_steps')
            else rf_best)

# .feature_importances_ is an array of length n_features.
# Each value is the total Gini importance for that feature,
# normalised so they sum to 1.0.
importances = rf_model.feature_importances_

# Create a sorted DataFrame for easy plotting.
feature_importance_df = pd.DataFrame({
    'Feature': feature_cols,
    'Importance': importances
}).sort_values('Importance', ascending=False)

# Plot top 20 features 
top_n = min(20, len(feature_importance_df))
fig, ax = plt.subplots(figsize=(10, 7))
top_features = feature_importance_df.head(top_n)

ax.barh(
    range(top_n),
    top_features['Importance'].values,
    color='steelblue',
    edgecolor='black',
    linewidth=0.5
)
ax.set_yticks(range(top_n))
ax.set_yticklabels(top_features['Feature'].values)
ax.invert_yaxis()  # Highest importance at the top
ax.set_xlabel('Feature Importance (Gini / MDI)')
ax.set_title(f'Top {top_n} Features Random Forest')
ax.grid(True, alpha=0.2, axis='x')

plt.tight_layout()
plt.savefig("rf_feature_importance.png")
plt.show()

# Print top 10 in text form for the thesis narrative.
print(f"\nTop 10 features:")
print(feature_importance_df.head(10).to_string(index=False))


# ### 5.7 Partial Dependence Plots (PDP)

# In[ ]:


# PARTIAL DEPENDENCE PLOTS (PDP)

#
# PDPs show the marginal effect of one feature on the predicted
# outcome, AVERAGING out the effects of all other features.
#
# HOW IT WORKS:
# For feature X_j:
#   1. Create a grid of values across X_j's range
#   2. For each grid value v:
#      a. Set X_j = v for ALL training samples
#      b. Predict with the model for all modified samples
#      c. Average the predictions - PDP(v)
#   3. Plot v vs PDP(v)
#
# The resulting curve shows how the model's prediction changes
# as X_j varies, holding everything else constant (on average).
#
# We plot PDPs for the top 4 non-country features to understand
# the relationship between lag/rolling features and predictions.
# Country dummies are excluded because they are binary (0/1)
# and their PDP would just be two points.

from sklearn.inspection import PartialDependenceDisplay

# Filter out country dummy features — keep only lag and rolling features.
non_country_features = [
    f for f in feature_cols if not f.startswith('Country_')
]

# Select the top 4 non-country features by Gini importance.
top_pdp_features = feature_importance_df[
    feature_importance_df['Feature'].isin(non_country_features)
].head(4)['Feature'].tolist()

if top_pdp_features:
    # Get the column indices in the feature_cols list.
    pdp_indices = [feature_cols.index(f) for f in top_pdp_features]

    fig, ax = plt.subplots(figsize=(14, 4))
    PartialDependenceDisplay.from_estimator(
        rf_model,                        # Fitted model
        X_train_raw[feature_cols],       # Training data
        pdp_indices,                     # Features to plot
        kind='average',                  # Average PDP (not individual)
        ax=ax,
        feature_names=feature_cols,      # For axis labels
        n_cols=4                         # Arrange in 4 columns
    )
    plt.suptitle('Partial Dependence Plots Random Forest',
                 fontsize=13, y=1.05)
    plt.tight_layout()
    plt.savefig("partial_dependence_plots.png")
    plt.show()
else:
    print("No non-country features available for PDP.")


# ### 5.8 Meta-Learner Weight Analysis

# In[ ]:


# META-LEARNER WEIGHT VISUALISATION

#
# Two complementary views:
# LEFT:  Bar chart of Ridge meta-learner coefficients.
#        These directly show how much each base learner
#        contributes to the stacked prediction.
# RIGHT: Correlation heatmap between base learner predictions
#        on the test set.  Lower correlation = more diverse
#        predictions = more room for the meta-learner to improve.

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# LEFT: Meta-learner coefficient bar chart
coefs = pd.Series(meta_learner.coef_, index=meta_X_train.columns)
colors_meta = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0']

axes[0].bar(coefs.index, coefs.values,
            color=colors_meta, edgecolor='black', linewidth=0.5)
axes[0].set_title('Meta-Learner Coefficients (Base Learner Weights)')
axes[0].set_ylabel('Coefficient Value')
# Horizontal line at zero for reference.
axes[0].axhline(y=0, color='gray', linestyle='--', lw=0.8)
axes[0].tick_params(axis='x', rotation=15)

# --- RIGHT: Prediction correlation heatmap ---
# Build a DataFrame of test-set predictions from all base learners.
test_pred_df = pd.DataFrame(test_predictions, index=X_test_raw.index)
corr = test_pred_df.corr()

sns.heatmap(corr, annot=True, fmt='.3f', cmap='coolwarm',
            center=0, ax=axes[1], square=True)
axes[1].set_title('Base Learner Prediction Correlation (Test Set)')

plt.tight_layout()
plt.savefig("meta_learner_analysis.png")
plt.show()

print("\nInterpretation: Lower correlation between base learners "
      "> more diverse > etter stacking.")


# ### 5.9 Statistical Significance-Cross-Validated Comparison

# In[ ]:


# CROSS-VALIDATED PERFORMANCE COMPARISON
# 

#
# To assess whether the performance differences between models
# are consistent (not due to a lucky test split), we compute
# 5-fold cross-validated RMSE on the TRAINING set for each
# base learner.
#
# The mean ± std of the CV scores shows:
#   - Mean: expected performance on unseen data
#   - Std: stability / consistency of performance across folds
#
# A model with lower mean AND lower std is preferable.
#
# The boxplot visualises the distribution of scores across folds,
# making it easy to spot outlier folds where a model struggled.

from sklearn.model_selection import cross_val_score

print("5-Fold Cross-Validated RMSE on Training Set:")

cv_results = {}
for name, model in base_learners.items():
    # cross_val_score returns NEGATIVE RMSE (sklearn convention).
    # We negate to get positive RMSE values.
    scores = cross_val_score(
        model, X_train_raw, y_train,
        cv=5,
        scoring='neg_root_mean_squared_error',
        n_jobs=-1
    )
    rmse_scores = -scores  # Convert to positive RMSE
    cv_results[name] = rmse_scores

    # Print mean ± std for each model.
    print(f"  {name:20s}: "
          f"{rmse_scores.mean():.4f} ± {rmse_scores.std():.4f}")

# Boxplot of CV score distributions
fig, ax = plt.subplots(figsize=(10, 5))
cv_df = pd.DataFrame(cv_results)
cv_df.boxplot(ax=ax, grid=True)
ax.set_title('Cross-Validated RMSE Distribution (5-Fold)')
ax.set_ylabel('RMSE')
plt.tight_layout()
plt.savefig("cv_comparison_boxplot.png")
plt.show()


# ---
# ## 6. CRISP-DM Phase 5 Deployment and Practical Implications
# 
# ### 6.1 Save Models and Artefacts

# In[ ]:


# SAVE TRAINED MODELS & ARTEFACTS
# 
#
# joblib serialises Python objects (including sklearn models)
# to disk as compressed binary files.  This allows us to:
#   1. Load the trained models later without retraining
#   2. Deploy them in a production prediction pipeline
#   3. Share exact model states for reproducibility
#
# We save:
#   - All 4 base learners (with their tuned hyperparameters)
#   - The meta-learner (Ridge regression)
#   - The feature scaler (to apply the same transformation
#     to new data without re-fitting)
#   - The model comparison table (as CSV)
#   - Feature column names (as JSON, for column alignment)

import joblib
import json as json_lib  # Renamed to avoid conflict with pandas json

# --- Save all trained model objects ---
models_to_save = {
    'elastic_net_best': elastic_best,
    'random_forest_best': rf_best,
    'xgboost_best': xgb_best,
    'svr_best': svr_best,
    'meta_learner_ridge': meta_learner,
    'feature_scaler': scaler
}

for name, model in models_to_save.items():
    filepath = f"{name}.joblib"
    joblib.dump(model, filepath)
    print(f"  Saved: {filepath}")

# Save the summary comparison table 
# CSV format for easy viewing in Excel / Google Sheets.
summary_df.to_csv("model_comparison_summary.csv", index=False)
print("\n  Saved: model_comparison_summary.csv")

# Save feature column names 
# When predicting on new data, we need to ensure the same columns
# (in the same order) are present.  Storing the column list
# guarantees alignment even if the new data has different countries.
with open("feature_columns.json", "w") as f:
    json_lib.dump(feature_cols, f)
print("  Saved: feature_columns.json")

print("\n All models and artefacts saved successfully.")


# ### 6.2 Prediction Pipeline Function

# In[ ]:


#
# This function encapsulates the complete prediction workflow:
#   1. Feature engineering (lags + rolling stats + YoY change)
#   2. One-hot encoding (aligned to training columns)
#   3. Base learner predictions (4 models)
#   4. Meta-learner combination (stacked prediction)
#
# It accepts new data in the SAME wide format as the original
# dataset (one column per year) and returns a DataFrame with
# country names, years, and predicted unemployment rates.
#
# USAGE IN PRODUCTION:
#   1. Load saved models:  model = joblib.load('xgboost_best.joblib')
#   2. Load feature columns: cols = json.load(open('feature_columns.json'))
#   3. Call this function with new data
#
# Nb: The function uses the global `feature_cols` and
# `create_enhanced_features` defined earlier.  In a production
# deployment, these would be imported from a separate module.
# 

def predict_unemployment(new_data_wide, df_cleaned, year_cols,
                        lag_years=3, base_learners=None,
                        meta_learner=None, scaler=None):
    """
    End-to-end prediction pipeline for new country-year data.

    Parameters
    ----------
    new_data_wide : pd.DataFrame
        Wide-format DataFrame with year columns (same structure as
        the cleaned training data).
    df_cleaned : pd.DataFrame
        Historical cleaned data (used for feature engineering context).
    year_cols : list of str
        Year column names (e.g., ['1991', ..., '2024']).
    lag_years : int, default=3
        Number of lag years used during training.
    base_learners : dict
        Dictionary mapping model names to fitted model objects.
    meta_learner : fitted model
        The Ridge meta-learner trained on OOF predictions.
    scaler : StandardScaler
        The scaler fitted on training data (for models that need it).

    Returns

    pd.DataFrame
        Columns: 'Country Name', 'Year', 'Predicted_Unemployment_Rate'
    """
    # Step 1: Feature engineering 
    # Convert wide-format input to long-format with lag features.
    features_df = create_enhanced_features(
        new_data_wide, year_cols, lag_years=lag_years
    )

    if features_df.empty:
        print("Warning: No valid feature rows generated. "
              "Check that the data has sufficient history.")
        return pd.DataFrame()

    # Step 2: One-hot encode country codes 
    features_df = pd.get_dummies(
        features_df, columns=['Country Code'], prefix='Country'
    )

    # Align columns with the training set.
    # New countries (not seen during training) get all-zero dummies.
    # Missing country columns are added as zeros.
    for col in feature_cols:
        if col not in features_df.columns:
            features_df[col] = 0

    # Select only the features the model expects, in the correct order.
    X_new = features_df[feature_cols]

    # Step 3: Generate base learner predictions
    base_preds = {}
    for name, model in base_learners.items():
        base_preds[name] = model.predict(X_new)

    # Step 4: Meta-learner combines predictions 
    meta_X = pd.DataFrame(base_preds)
    final_pred = meta_learner.predict(meta_X)

    # Step 5: Package results
    results = features_df[['Country Name', 'Year']].copy()
    results['Predicted_Unemployment_Rate'] = final_pred

    return results


# Print usage instructions 
print("Prediction pipeline function defined.")
print("\nUsage example:")
print("  predictions = predict_unemployment(")
print("      new_data_wide=df_cleaned,")
print("      df_cleaned=df_cleaned,")
print("      year_cols=year_cols,")
print("      base_learners=base_learners,")
print("      meta_learner=meta_learner,")
print("      scaler=scaler")
print("  )")


# In[ ]:


# Ensure the model is trained
xgb_pipe.fit(X_train, y_train)

# Save the model
with open('xgb_model.pkl', 'wb') as f:
    pickle.dump(xgb_pipe, f)

print("XGBoost model saved as xgb_model.pkl")


# ---
# ## 7. Conclusion
