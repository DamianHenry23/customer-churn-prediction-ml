
import pytest

from app.predict import predict_churn


# ------------------------------------------
# Sample customer data
# ------------------------------------------

@pytest.fixture
def valid_customer():
    return {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 60,
        "PhoneService": "Yes",
        "MultipleLines": "No",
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
    }


# ------------------------------------------
# Test 1: Valid customer prediction
# ------------------------------------------

def test_valid_customer_prediction(valid_customer):

    result = predict_churn(valid_customer)

    assert isinstance(result, dict)

    assert "prediction" in result
    assert "probability" in result
    assert "risk" in result


# ------------------------------------------
# Test 2: Prediction probability is valid
# ------------------------------------------

def test_probability_is_within_valid_range(valid_customer):

    result = predict_churn(valid_customer)

    assert 0 <= result["probability"] <= 100


# ------------------------------------------
# Test 3: Prediction labels are valid
# ------------------------------------------

def test_prediction_and_risk_labels(valid_customer):

    result = predict_churn(valid_customer)

    assert result["prediction"] in ["Yes", "No"]

    assert result["risk"] in ["Low", "Medium", "High"]


# ------------------------------------------
# Test 4: Missing customer information
# ------------------------------------------

def test_missing_customer_information(valid_customer):

    del valid_customer["tenure"]

    with pytest.raises(ValueError, match="Missing customer information"):
        predict_churn(valid_customer)


# ------------------------------------------
# Test 5: Invalid categorical information
# ------------------------------------------

def test_invalid_customer_category(valid_customer):

    valid_customer["Partner"] = "Maybe"

    with pytest.raises(ValueError, match="Invalid value for Partner"):
        predict_churn(valid_customer)


# ------------------------------------------
# Test 6: Invalid numerical information
# ------------------------------------------

def test_invalid_customer_tenure(valid_customer):

    valid_customer["tenure"] = 100

    with pytest.raises(ValueError, match="Tenure must be between 0 and 72"):
        predict_churn(valid_customer)


# ------------------------------------------
# Test 7: Prediction consistency
# ------------------------------------------

def test_prediction_consistency(valid_customer):

    first_result = predict_churn(valid_customer)

    second_result = predict_churn(valid_customer)

    assert first_result == second_result
