# ==========================================
# CUSTOMER CHURN PREDICTION
# Streamlit Web Application
# File: streamlit_app.py
# ==========================================

import streamlit as st

from predict import predict_churn


# ------------------------------------------
# 1. Page configuration
# ------------------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)


# ------------------------------------------
# 2. Application heading
# ------------------------------------------

st.title("📊 Customer Churn Prediction")

st.write(
    "Enter customer information below to predict "
    "the likelihood of customer churn."
)

st.divider()


# ------------------------------------------
# 3. Customer information form
# ------------------------------------------

with st.form("customer_information"):

    st.subheader("Customer Information")

    col1, col2, col3 = st.columns(3)

    with col1:

        gender = st.selectbox("Gender", ["Female", "Male"])

        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        partner = st.selectbox("Has Partner?", ["Yes", "No"])
        dependents = st.selectbox("Has Dependents?", ["Yes", "No"])

        tenure = st.number_input(
            "Tenure (months)",
            min_value=0,
            max_value=72,
            value=12
        )

    with col2:

        phone_service = st.selectbox("Phone Service", ["Yes", "No"])

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["No", "Yes", "No phone service"]
        )

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

    with col3:

        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

    st.divider()

    st.subheader("Contract and Billing")

    col4, col5 = st.columns(2)

    with col4:

        contract = st.selectbox(
            "Contract Type",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless_billing = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    with col5:

        monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            value=85.0,
            step=1.0
        )

        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            value=1020.0,
            step=10.0
        )

    st.divider()

    submitted = st.form_submit_button(
        "Predict Customer Churn",
        type="primary",
        use_container_width=True
    )


# ------------------------------------------
# 4. Generate prediction
# ------------------------------------------

if submitted:

    customer_data = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    try:

        result = predict_churn(customer_data)

        st.divider()
        st.subheader("Prediction Results")

        result_col1, result_col2, result_col3 = st.columns(3)

        with result_col1:
            st.metric(
                "Churn Probability",
                f"{result['probability']}%"
            )

        with result_col2:
            st.metric(
                "Predicted Churn",
                result["prediction"]
            )

        with result_col3:
            st.metric(
                "Customer Risk",
                result["risk"]
            )

        st.progress(result["probability"] / 100)

        if result["prediction"] == "Yes":

            st.warning(
                "This customer is predicted to churn. "
                "Consider reviewing their service experience "
                "and retention options."
            )

        else:

            st.success(
                "This customer is predicted to stay."
            )

    except (ValueError, TypeError) as error:

        st.error(f"Unable to generate prediction: {error}")


# ------------------------------------------
# 5. Application footer
# ------------------------------------------

st.divider()

st.caption(
    "Customer Churn Prediction | "
    "Machine Learning Project | Logistic Regression"
)
