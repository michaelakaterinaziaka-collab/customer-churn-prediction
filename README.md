# Customer Churn Prediction (Machine Learning & Streamlit)
This project predicts whether a telecom customer is likely to churn using machine learning.
It covers the full ML lifecycle: data preprocessing, model training, evaluation, and deployment through an interactive Streamlit web application.

# Project Overview
Customer churn is a major challenge in the telecom industry.
The goal of this project is to identify customers who are likely to leave so that preventive actions can be taken in advance.

This project focuses on:

-Handling imbalanced data
-Optimizing recall to detect as many churners as possible
-Providing interpretable results through probability and risk levels

# Dataset
The dataset used in this project is the **Telco Customer Churn Dataset**.
It contains customer demographic information, account details, and service usage data.
Source: Kaggle - Telco Customer Churn
link: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

# Features
End‑to‑end ML pipeline

-Hyperparameter tuning & model selection

-Best model saved and reused for inference

-Streamlit web app for real‑time predictions

# Outputs:

Churn prediction (Yes / No)

Churn probability

Risk level (Low / Medium / High)

# Model Details
-Best Model: XGBoost Classifier (XGBClassifier)

-Primary Evaluation Metric: Recall

-Why Recall?  
 Missing a churner (false negative) is more costly than a false alarm, so maximizing recall is essential.

# Project Structure
```text
Customer_churn_app/
│
├── app.py # Streamlit web application
├── customer_churn_model.pkl # Trained ML model
├── encoders.pkl # Encoders for categorical features
├── requirements.txt # Required Python libraries
├── README.md # Project documentation
└── notebooks/
    └── Customer_churn_prediction.ipynb # Model development notebook
```
# How to Run the Application Locally
1. Clone or download this repository
2. Navigate to the project folder
3. Install dependencies:
  ```bash
     pip install -r requirements.txt
  ```
# Run the Streamlit app:
  streamlit run app.py

# Open the browser at:
  http://localhost:8501

# Input Features
The application uses the following customer attributes:

Gender

Senior Citizen

Partner

Dependents

Tenure

Phone Service

Multiple Lines

Internet Service

Online Security

Online Backup

Device Protection

Tech Support

Streaming TV

Streaming Movies

Contract Type

Paperless Billing

Payment Method

Monthly Charges

Total Charges

All categorical features are encoded using the same encoders from training.

# Output
The app displays:

1. Churn Prediction: Likely / Not Likely

2. Churn Probability: Percentage

3. Risk Level:
   -Low
   -Medium
   -High

# Notes
The model and encoders are loaded from pickle files.

Input values must match the categories seen during training.

Risk thresholds can be adjusted depending on business requirements.

# Future Improvements
- Add SHAP or feature‑importance explanations

- Deploy the app online (Streamlit Cloud / Render)

- Add logging and input validation


# Author
Michaela Katerina Ziaka  
This project was developed as a first end‑to‑end machine learning project, demonstrating both modeling and deployment skills.
This project was created for educational and portfolio purposes.