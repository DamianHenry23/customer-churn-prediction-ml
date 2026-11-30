
# ==========================================
# CUSTOMER CHURN PREDICTION
# Test Saved Machine Learning Model
# ==========================================

import pandas as pd
import joblib

# 1. Load the saved model

saved_model = joblib.load("models/churn_model.pkl")

model = saved_model["model"]
threshold = saved_model["threshold"]

print("\n========== SAVED MODEL TEST ==========")

print("Model loaded successfully!")
print("Prediction threshold:", threshold)

# 2. Load prepared customer data

X = pd.read_csv("data/processed/features.csv")
y = pd.read_csv("data/processed/target.csv").squeeze()

# 3. Select one customer for prediction

customer = X.iloc[[0]]
actual_result = y.iloc[0]

# 4. Predict churn probability

probability = model.predict_proba(customer)[0][1]

# 5. Make prediction using saved threshold

prediction = int(probability >= threshold)

# 6. Display results

print("\n========== CUSTOMER PREDICTION ==========")

print("Predicted churn probability:",
      round(probability * 100, 2), "%")

if prediction == 1:
    print("Prediction: CUSTOMER MAY CHURN")
else:
    print("Prediction: CUSTOMER LIKELY TO STAY")

print("\nActual result:",
      "CHURN" if actual_result == 1 else "STAY")

print("\n========== TEST COMPLETE ==========")
