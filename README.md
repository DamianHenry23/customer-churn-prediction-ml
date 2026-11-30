# Customer Churn Prediction – Machine Learning Project

## Project Overview

This project uses machine learning to predict whether a telecommunications customer is likely to leave a company (customer churn).

It uses the IBM Telco Customer Churn dataset and a Logistic Regression classification model to estimate churn probability and assign each customer a risk category.

The project includes data analysis, preprocessing, model training, model evaluation, a reusable prediction system, automated tests, and an interactive web application built with Streamlit.

## Features

- Exploratory Data Analysis (EDA) and data quality checks
- Data cleaning and preprocessing
- Feature engineering and preparation
- Logistic Regression classification model
- Model evaluation using accuracy, precision, recall, F1-score, and confusion matrix
- Customer churn probability predictions
- Low, Medium, and High customer risk classification
- Interactive Streamlit web application
- Automated testing with pytest

## Technologies Used

- **Python 3.12**
- **Pandas** – Data manipulation and analysis
- **Scikit-learn** – Machine learning and model evaluation
- **Matplotlib & Seaborn** – Data visualization
- **Joblib** – Saving and loading the trained model
- **Streamlit** – Interactive web application
- **Pytest** – Automated testing
- **Git & GitHub** – Version control

## Dataset

The project uses the IBM Telco Customer Churn dataset.

- 7,043 customer records
- 21 original columns
- Customer demographics, account information, services, and billing details
- Target variable: `Churn` (Yes/No)

The dataset was cleaned and prepared before model training. The final feature dataset contains 30 processed features.

## Machine Learning Approach

A Logistic Regression classification model was trained using a Scikit-learn pipeline.

The pipeline includes:

1. StandardScaler for feature scaling
2. Logistic Regression for churn classification
3. Class weighting to help address the imbalance between customers who churn and those who do not

The dataset was split into training and testing sets using an 80/20 split, with stratification to preserve the churn distribution.

The trained model was saved using Joblib and reused by the prediction system.

## Model Performance

The model was evaluated on a separate test dataset of 1,409 customer records.

| Metric | Result |
|---|---:|
| Accuracy | 74.02% |
| Churn Precision | 51% |
| Churn Recall | 79% |
| Churn F1-score | 62% |

The model achieved 79% recall for customers who churned. This means it identified approximately 79% of actual churn cases in the test dataset.

Class weighting was used to improve the model's ability to identify customers at risk of leaving, rather than focusing only on overall accuracy.

## Customer Risk Classification

The prediction system converts churn probability into three risk categories:

| Churn Probability | Risk Category |
|---|---|
| Below 30% | Low |
| 30% to below 60% | Medium |
| 60% or above | High |

The application displays the predicted churn outcome, probability, and customer risk category.

## Project Structure

```text
customer-churn-prediction/
│
├── app/
│   ├── predict.py
│   └── streamlit_app.py
│
├── data/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   ├── cleaned_customer_churn.csv
│   └── processed/
│       ├── features.csv
│       └── target.csv
│
├── models/
│   └── churn_model.pkl
│
├── reports/
│   ├── churn_by_contract.png
│   ├── monthly_charges_by_churn.png
│   └── tenure_by_churn.png
│
├── src/
│   ├── explore_data.py
│   ├── check_data_quality.py
│   ├── clean_data.py
│   ├── analyze_churn.py
│   ├── prepare_data.py
│   └── train_model.py
│
├── tests/
│   └── test_prediction_system.py
│
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd customer-churn-prediction
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with your repository URL.

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

For Windows Git Bash:

```bash
source venv/Scripts/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## Run the Application

Start the Streamlit application:

```bash
streamlit run app/streamlit_app.py
```

Streamlit will open the application in your web browser.

Enter customer information and submit the form to receive a churn prediction, probability, and risk category.

## Run the Prediction Script

To test the prediction system directly from the terminal:

```bash
python app/predict.py
```

## Run Automated Tests

Run the automated test suite:

```bash
python -m pytest -v
```

The project currently includes seven automated tests covering:

- Valid customer predictions
- Probability range validation
- Prediction and risk classification
- Missing customer information
- Invalid customer categories
- Invalid customer tenure
- Prediction consistency

**Latest test result: 7 tests passed.**

## Key Findings

Exploratory data analysis identified several patterns associated with customer churn:

- Month-to-month customers had a churn rate of 42.71%.
- One-year contract customers had a churn rate of 11.27%.
- Two-year contract customers had a churn rate of 2.83%.
- Customers who churned had a shorter average tenure than customers who stayed.
- Customers who churned had higher average monthly charges.

These findings helped identify customer characteristics associated with increased churn risk.

## Future Improvements

Potential future enhancements include:

- Compare Logistic Regression with Random Forest and other classification models.
- Improve model performance through hyperparameter tuning.
- Add model explainability to show which factors influence predictions.
- Deploy the application to a cloud hosting platform.
- Monitor model performance using new customer data.

## Disclaimer

This project is intended for educational and portfolio purposes. Predictions are estimates based on historical data and should not be treated as guaranteed outcomes.

## Author

Created as a machine learning portfolio project using Python and Scikit-learn.