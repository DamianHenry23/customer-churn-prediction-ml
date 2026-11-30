
# ==========================================
# CUSTOMER CHURN PREDICTION
# Data Quality Investigation
# File: check_data_quality.py
# ==========================================

import pandas as pd
from pathlib import Path

# Locate project and dataset
project_folder = Path(__file__).resolve().parent.parent

file_path = (
    project_folder
    / "data"
    / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

# Load dataset
df = pd.read_csv(file_path)

print("\n========== DATA QUALITY INVESTIGATION ==========\n")

# 1. Check TotalCharges data type
print("1. ORIGINAL DATA TYPE")
print("------------------------------------------")
print(df["TotalCharges"].dtype)

# 2. Find empty or whitespace-only values
empty_values = df["TotalCharges"].astype(str).str.strip() == ""

print("\n2. EMPTY TOTALCHARGES VALUES")
print("------------------------------------------")
print(f"Empty values found: {empty_values.sum()}")

# 3. Temporarily convert TotalCharges to numbers
total_charges_numeric = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# 4. Identify values that could not be converted
invalid_values = total_charges_numeric.isnull()

print("\n3. VALUES THAT COULD NOT BE CONVERTED")
print("------------------------------------------")
print(f"Invalid or missing values: {invalid_values.sum()}")

# 5. Display affected customer records
print("\n4. AFFECTED CUSTOMER RECORDS")
print("------------------------------------------")

print(
    df.loc[
        invalid_values,
        ["customerID", "tenure", "TotalCharges", "Churn"]
    ]
)

# 6. Show the new numerical data type
print("\n5. CONVERTED DATA TYPE")
print("------------------------------------------")
print(total_charges_numeric.dtype)

print("\n========== INVESTIGATION COMPLETE ==========\n")
