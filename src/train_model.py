
# ==========================================
# CUSTOMER CHURN PREDICTION
# Final Model Training and Evaluation
# ==========================================

import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load prepared datasets

X = pd.read_csv("data/processed/features.csv")
y = pd.read_csv("data/processed/target.csv").squeeze()

# 2. Split training and testing data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n========== FINAL MODEL TRAINING ==========")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# 3. Create the selected model

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])

# 4. Train the model

model.fit(X_train, y_train)

print("\nFinal model training completed!")

# 5. Select our threshold

threshold = 0.5

# 6. Predict churn probabilities

probabilities = model.predict_proba(X_test)[:, 1]

# 7. Apply the selected threshold

predictions = (probabilities >= threshold).astype(int)

# 8. Evaluate final performance

accuracy = accuracy_score(y_test, predictions)

print("\n========== FINAL MODEL RESULTS ==========")

print("Selected threshold:", threshold)

print("\nAccuracy:",
      round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# 9. Save the trained model

os.makedirs("models", exist_ok=True)

joblib.dump(
    {
        "model": model,
        "threshold": threshold
    },
    "models/churn_model.pkl"
)

print("\nModel saved successfully!")
print("Location: models/churn_model.pkl")

print("\n========== PROJECT MILESTONE COMPLETE ==========")

