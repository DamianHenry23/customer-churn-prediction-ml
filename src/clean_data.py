
# ==========================================
# CUSTOMER CHURN PREDICTION
# Stage 4: Data Cleaning
# File: clean_data.py
# ==========================================

import pandas as pd
from pathlib import Path

# ------------------------------------------
# 1. Locate and load the original dataset
# ------------------------------------------

project_folder = Path(__file__).resolve().parent.parent

file_path = (
    project_folder
    / "data"
    / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

df = pd.read_csv(file_path)

print("\n========== DATA CLEANING ==========\n")

# ------------------------------------------
# 2. Convert TotalCharges into numeric data
# ------------------------------------------

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# ------------------------------------------
# 3. Check missing values before cleaning
# ------------------------------------------

print("1. MISSING VALUES BEFORE CLEANING")
print("------------------------------------------")

print(df.isnull().sum())

# ------------------------------------------
# 4. Replace missing TotalCharges with zero
# ------------------------------------------

df["TotalCharges"] = df["TotalCharges"].fillna(0)

# ------------------------------------------
# 5. Check missing values after cleaning
# ------------------------------------------

print("\n2. MISSING VALUES AFTER CLEANING")
print("------------------------------------------")

print(df.isnull().sum())

# ------------------------------------------
# 6. Verify TotalCharges data type
# ------------------------------------------

print("\n3. TOTALCHARGES DATA TYPE")
print("------------------------------------------")

print(df["TotalCharges"].dtype)

# ------------------------------------------
# 7. Verify dataset size
# ------------------------------------------

print("\n4. FINAL DATASET SIZE")
print("------------------------------------------")

print(f"Total customers: {df.shape[0]}")
print(f"Total columns: {df.shape[1]}")

# ------------------------------------------
# 8. Save cleaned dataset
# ------------------------------------------

output_path = (
    project_folder
    / "data"
    / "cleaned_customer_churn.csv"
)

df.to_csv(output_path, index=False)

print("\n5. CLEANED DATASET SAVED")
print("------------------------------------------")

print(output_path)

print("\n========== DATA CLEANING COMPLETE ==========\n")
