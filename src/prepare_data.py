
# ==========================================
# CUSTOMER CHURN PREDICTION
# Stage 6: Machine Learning Data Preparation
# File: prepare_data.py
# ==========================================

import pandas as pd
from pathlib import Path

# ------------------------------------------
# 1. Locate and load cleaned dataset
# ------------------------------------------

project_folder = Path(__file__).resolve().parent.parent

file_path = (
    project_folder
    / "data"
    / "cleaned_customer_churn.csv"
)

df = pd.read_csv(file_path)

print("\n========== MACHINE LEARNING PREPARATION ==========\n")

# ------------------------------------------
# 2. Remove customerID
# ------------------------------------------

df = df.drop(columns=["customerID"])

print("1. CUSTOMER ID REMOVED")
print("------------------------------------------")
print("customerID has been removed.")

# ------------------------------------------
# 3. Convert target column into numbers
# ------------------------------------------

df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

print("\n2. TARGET COLUMN ENCODED")
print("------------------------------------------")
print(df["Churn"].value_counts())

# ------------------------------------------
# 4. Separate features (X) and target (y)
# ------------------------------------------

X = df.drop(columns=["Churn"])

y = df["Churn"]

# ------------------------------------------
# 5. Convert categorical features
#    using One-Hot Encoding
# ------------------------------------------

X = pd.get_dummies(
    X,
    drop_first=True,
    dtype=int
)

# ------------------------------------------
# 6. Display preparation results
# ------------------------------------------

print("\n3. MACHINE LEARNING FEATURES")
print("------------------------------------------")

print(f"Total customer records: {X.shape[0]}")
print(f"Total numerical features: {X.shape[1]}")

print("\nFirst five prepared records:")
print(X.head())

# ------------------------------------------
# 7. Check for remaining text columns
# ------------------------------------------

print("\n4. DATA TYPE CHECK")
print("------------------------------------------")

print(X.dtypes.value_counts())

# ------------------------------------------
# 8. Check target values
# ------------------------------------------

print("\n5. TARGET VALUES")
print("------------------------------------------")

print(y.value_counts())

# ------------------------------------------
# 9. Save prepared data
# ------------------------------------------

output_folder = project_folder / "data" / "processed"

output_folder.mkdir(exist_ok=True)

X.to_csv(
    output_folder / "features.csv",
    index=False
)

y.to_csv(
    output_folder / "target.csv",
    index=False
)

print("\n6. PREPARED DATA SAVED")
print("------------------------------------------")

print("data/processed/features.csv")
print("data/processed/target.csv")

print("\n========== PREPARATION COMPLETE ==========\n")
