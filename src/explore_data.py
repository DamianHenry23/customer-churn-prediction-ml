# ==========================================
# CUSTOMER CHURN PREDICTION
# Stage 3: Exploratory Data Analysis (EDA)
# File: explore_data.py
# ==========================================

import pandas as pd
from pathlib import Path

# ------------------------------------------
# 1. Locate and load the dataset
# ------------------------------------------

project_folder = Path(__file__).resolve().parent.parent

file_path = project_folder / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

print("\n========== CUSTOMER CHURN DATASET ==========\n")

df = pd.read_csv(file_path)

# ------------------------------------------
# 2. Display dataset size
# ------------------------------------------

print("1. DATASET SIZE")
print("------------------------------------------")
print(f"Total customers: {df.shape[0]}")
print(f"Total columns:   {df.shape[1]}")

# ------------------------------------------
# 3. Display first five records
# ------------------------------------------

print("\n2. FIRST FIVE CUSTOMER RECORDS")
print("------------------------------------------")
print(df.head())

# ------------------------------------------
# 4. Display column information
# ------------------------------------------

print("\n3. DATASET INFORMATION")
print("------------------------------------------")
df.info()

# ------------------------------------------
# 5. Check for missing values
# ------------------------------------------

print("\n4. MISSING VALUES")
print("------------------------------------------")
print(df.isnull().sum())

# ------------------------------------------
# 6. Check for duplicate records
# ------------------------------------------

print("\n5. DUPLICATE RECORDS")
print("------------------------------------------")
print(f"Duplicate rows: {df.duplicated().sum()}")

# ------------------------------------------
# 7. Examine customer churn distribution
# ------------------------------------------

print("\n6. CUSTOMER CHURN DISTRIBUTION")
print("------------------------------------------")
print(df["Churn"].value_counts())

print("\nChurn percentages:")
print(df["Churn"].value_counts(normalize=True) * 100)

# ------------------------------------------
# 8. Examine numerical data
# ------------------------------------------

print("\n7. NUMERICAL DATA SUMMARY")
print("------------------------------------------")
print(df.describe())

# ------------------------------------------
# 9. Examine customer contract types
# ------------------------------------------

print("\n8. CUSTOMER CONTRACT TYPES")
print("------------------------------------------")
print(df["Contract"].value_counts())

print("\n========== EDA INSPECTION COMPLETE ==========\n")