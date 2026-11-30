
# ==========================================
# CUSTOMER CHURN PREDICTION
# Stage 5: Churn Analysis
# File: analyze_churn.py
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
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

# Create reports folder if it doesn't exist
reports_folder = project_folder / "reports"
reports_folder.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

print("\n========== CUSTOMER CHURN ANALYSIS ==========\n")

# ------------------------------------------
# 2. Churn rate by contract type
# ------------------------------------------

contract_churn = (
    df.groupby("Contract")["Churn"]
    .apply(lambda values: (values == "Yes").mean() * 100)
    .sort_values(ascending=False)
)

print("1. CHURN RATE BY CONTRACT TYPE")
print("------------------------------------------")
print(contract_churn.round(2))

plt.figure(figsize=(9, 5))

sns.barplot(
    x=contract_churn.index,
    y=contract_churn.values
)

plt.title("Customer Churn Rate by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Churn Rate (%)")
plt.ylim(0, 100)

plt.tight_layout()

plt.savefig(
    reports_folder / "churn_by_contract.png"
)

plt.show()

# ------------------------------------------
# 3. Customer tenure distribution
# ------------------------------------------

print("\n2. AVERAGE TENURE BY CHURN STATUS")
print("------------------------------------------")

print(
    df.groupby("Churn")["tenure"]
    .mean()
    .round(2)
)

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="tenure",
    hue="Churn",
    bins=30,
    kde=True,
    element="step"
)

plt.title("Customer Tenure Distribution by Churn")
plt.xlabel("Tenure (Months)")
plt.ylabel("Number of Customers")

plt.tight_layout()

plt.savefig(
    reports_folder / "tenure_by_churn.png"
)

plt.show()

# ------------------------------------------
# 4. Monthly charges by churn status
# ------------------------------------------

print("\n3. AVERAGE MONTHLY CHARGES BY CHURN")
print("------------------------------------------")

print(
    df.groupby("Churn")["MonthlyCharges"]
    .mean()
    .round(2)
)

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Churn",
    y="MonthlyCharges"
)

plt.title("Monthly Charges by Customer Churn")
plt.xlabel("Churn")
plt.ylabel("Monthly Charges")

plt.tight_layout()

plt.savefig(
    reports_folder / "monthly_charges_by_churn.png"
)

plt.show()

print("\n========== CHURN ANALYSIS COMPLETE ==========\n")
print("Charts saved in the reports folder.")
