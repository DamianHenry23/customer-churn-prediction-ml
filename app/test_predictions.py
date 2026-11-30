
# ==========================================
# CUSTOMER CHURN PREDICTION
# Stage 5: Prediction System Testing
# File: test_predictions.py
# ==========================================

from predict import predict_churn


# ------------------------------------------
# Three different customer profiles
# ------------------------------------------

customers = {

    "Test 1 - Loyal Customer": {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 60,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 65.00,
        "TotalCharges": 3900.00
    },

    "Test 2 - New Customer": {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.00,
        "TotalCharges": 170.00
    },

    "Test 3 - High-Cost Customer": {
        "gender": "Male",
        "SeniorCitizen": 1,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 8,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 105.00,
        "TotalCharges": 840.00
    }
}


# ------------------------------------------
# Run prediction tests
# ------------------------------------------

print("\n========== CUSTOMER PREDICTION TESTS ==========\n")

for customer_name, customer_data in customers.items():

    result = predict_churn(customer_data)

    print(customer_name)
    print("------------------------------------------")

    print("Predicted Churn:", result["prediction"])

    print("Churn Probability:", result["probability"], "%")

    print("Risk Classification:", result["risk"])

    print()


print("========== TESTING COMPLETE ==========")
