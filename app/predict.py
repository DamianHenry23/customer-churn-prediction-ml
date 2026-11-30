
# ==========================================
# CUSTOMER CHURN PREDICTION
# Stage 5: Build the Prediction System
# File: predict.py
# ==========================================

import pandas as pd
import joblib

from pathlib import Path


# ------------------------------------------
# 1. Locate project files
# ------------------------------------------

PROJECT_FOLDER = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_FOLDER / "models" / "churn_model.pkl"

FEATURES_PATH = (
    PROJECT_FOLDER / "data" / "processed" / "features.csv"
)

DATA_PATH = (
    PROJECT_FOLDER / "data" / "cleaned_customer_churn.csv"
)


# ------------------------------------------
# 2. Load trained model and reference data
# ------------------------------------------

model_bundle = joblib.load(MODEL_PATH)

model = model_bundle["model"]

threshold = model_bundle["threshold"]

feature_columns = pd.read_csv(
    FEATURES_PATH,
    nrows=0
).columns.tolist()

reference_data = pd.read_csv(DATA_PATH)

required_columns = [
    column for column in reference_data.columns
    if column not in ["customerID", "Churn"]
]

# Explicitly define categorical columns

categorical_columns = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod"
]

numerical_columns = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]


# ------------------------------------------
# 3. Prediction function
# ------------------------------------------

def predict_churn(customer_data):

    # Check required customer information

    missing_columns = [
        column for column in required_columns
        if column not in customer_data
    ]

    if missing_columns:
        raise ValueError(
            f"Missing customer information: {missing_columns}"
        )

    # Create customer DataFrame

    customer = pd.DataFrame(
        [customer_data]
    )[required_columns]

    # Validate categorical values

    for column in categorical_columns:

        allowed_values = (
            reference_data[column].dropna().unique()
        )

        if customer[column].iloc[0] not in allowed_values:
            raise ValueError(
                f"Invalid value for {column}. "
                f"Allowed values: {list(allowed_values)}"
            )

    # Convert numerical values

    for column in numerical_columns:

        customer[column] = pd.to_numeric(
            customer[column],
            errors="raise"
        )

    # Check for missing values

    if customer.isnull().any().any():
        raise ValueError(
            "Customer information cannot contain missing values."
        )

    # Check numerical values are finite

    numeric_values = customer[numerical_columns]

    if not numeric_values.map(
        lambda value: pd.notna(value) and abs(value) != float("inf")
    ).all().all():
        raise ValueError(
            "Numerical values must be finite."
        )

    # --------------------------------------
    # 4. Validate numerical information
    # --------------------------------------

    if customer["SeniorCitizen"].iloc[0] not in [0, 1]:
        raise ValueError("SeniorCitizen must be 0 or 1.")

    if not 0 <= customer["tenure"].iloc[0] <= 72:
        raise ValueError("Tenure must be between 0 and 72 months.")

    if customer["MonthlyCharges"].iloc[0] < 0:
        raise ValueError("MonthlyCharges cannot be negative.")

    if customer["TotalCharges"].iloc[0] < 0:
        raise ValueError("TotalCharges cannot be negative.")

    # --------------------------------------
    # 5. Prepare customer features
    # --------------------------------------

    # Preserve original training categories

    for column in categorical_columns:

        categories = sorted(
            reference_data[column].dropna().unique().tolist()
        )

        customer[column] = pd.Categorical(
            customer[column],
            categories=categories
        )

    # Apply one-hot encoding

    customer_encoded = pd.get_dummies(
        customer,
        columns=categorical_columns,
        drop_first=True,
        dtype=int
    )

    # Match the original 30 training features

    customer_encoded = customer_encoded.reindex(
        columns=feature_columns,
        fill_value=0
    )

   
    # --------------------------------------
    # 7. Generate churn prediction
    # --------------------------------------

    probability = model.predict_proba(
        customer_encoded
    )[0][1]

    prediction = int(probability >= threshold)

    # --------------------------------------
    # 8. Classify customer risk
    # --------------------------------------

    if probability < 0.30:
        risk = "Low"

    elif probability < 0.60:
        risk = "Medium"

    else:
        risk = "High"

    # --------------------------------------
    # 9. Return prediction results
    # --------------------------------------

    return {
        "prediction": (
            "Yes" if prediction == 1 else "No"
        ),
        "probability": round(probability * 100, 2),
        "risk": risk
    }


# ------------------------------------------
# 10. Test with a sample customer
# ------------------------------------------

if __name__ == "__main__":

    sample_customer = {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.00,
        "TotalCharges": 1020.00
    }

    result = predict_churn(sample_customer)

    print("\n========== CUSTOMER CHURN PREDICTION ==========")

    print("Predicted Churn:", result["prediction"])

    print("Churn Probability:", result["probability"], "%")

    print("Customer Risk:", result["risk"])

    print("\n===============================================")
