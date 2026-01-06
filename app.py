import numpy as np
import pandas as pd
import pickle
import streamlit as st

# Loading the saved model
model_data = pickle.load(open("customer_churn_model.pkl", 'rb'))
loaded_model = model_data["model"]
encoders = pickle.load(open("encoders.pkl", "rb"))

# creating a function for prediction
def churn_prediction(input_data):
    # changing the input_data to dataframe
    input_df = pd.DataFrame([input_data])

    # Encoding categorical features 
    categorical_cols = [
        "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
        "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
        "PaperlessBilling", "PaymentMethod"
    ]

    for col in categorical_cols:
        input_df[col] = encoders[col].transform(input_df[col])

    prediction = loaded_model.predict(input_df)
    proba = loaded_model.predict_proba(input_df)[0, 1]
    print(prediction)

    if (prediction[0] == 0):
        msg =  'The customer is not likely to churn'
    else:
        msg = 'The customer is likely to churn' 
    return msg, proba


def main():

    # giving a title
    st.title('Customer Churn Prediction Web App')

    # getting the input data from the user
    gender = st.selectbox('Gender', ("Male", "Female"))
    SeniorCitizen = st.selectbox('Senior Citizen', ("Yes", "No"))
    Partner = st.selectbox('Partner', ("Yes", "No"))
    Dependents = st.selectbox('Dependents', ("Yes", "No"))
    tenure = st.number_input('Tenure (in months)', min_value=0, max_value=72, value=1)
    PhoneService = st.selectbox('Phone Service', ("Yes", "No"))
    MultipleLines = st.selectbox('Multiple Lines', ("Yes", "No","No phone service"))
    InternetService = st.selectbox('Internet Service', ("DSL", "Fiber optic", "No"))
    OnlineSecurity = st.selectbox('Online Security', ("Yes", "No","No internet service"))
    OnlineBackup = st.selectbox('Online Backup', ("Yes", "No","No internet service"))
    DeviceProtection = st.selectbox('Device Protection', ("Yes", "No","No internet service"))
    TechSupport = st.selectbox('Tech Support', ("Yes", "No","No internet service"))
    StreamingTV = st.selectbox('Streaming TV', ("Yes", "No","No internet service"))
    StreamingMovies = st.selectbox('Streaming Movies', ("Yes", "No","No internet service"))
    Contract = st.selectbox('Contract', ("Month-to-month", "One year", "Two year"))
    PaperlessBilling = st.selectbox('Paperless Billing', ("Yes", "No"))
    PaymentMethod = st.selectbox('Payment Method', ("Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"))
    MonthlyCharges = st.number_input('Monthly Charges', min_value=0.0, value=0.0)
    TotalCharges = st.number_input('Total Charges', min_value=0.0, value=0.0)

    # code for prediction
    prediction = ''

    # creating a button for prediction
    if st.button('Churn Test Result'):
        # CHANGED: pass a DICT (not a list) + map SeniorCitizen to 0/1
        input_data = {
            "gender": gender,
            "SeniorCitizen": 1 if SeniorCitizen == "Yes" else 0,
            "Partner": Partner,
            "Dependents": Dependents,
            "tenure": int(tenure),
            "PhoneService": PhoneService,
            "MultipleLines": MultipleLines,
            "InternetService": InternetService,
            "OnlineSecurity": OnlineSecurity,
            "OnlineBackup": OnlineBackup,
            "DeviceProtection": DeviceProtection,
            "TechSupport": TechSupport,
            "StreamingTV": StreamingTV,
            "StreamingMovies": StreamingMovies,
            "Contract": Contract,
            "PaperlessBilling": PaperlessBilling,
            "PaymentMethod": PaymentMethod,
            "MonthlyCharges": float(MonthlyCharges),
            "TotalCharges": float(TotalCharges)
        }

        result, proba = churn_prediction(input_data)
        if proba is not None:
            st.info(f"Churn probability: {proba: .2%}")

            # Risk levels
            if proba < 0.33:
                st.success("Risk Level: Low")
            elif proba < 0.66:
                st.warning("Risk Level: Medium")
            else:
                st.error("Risk Level: High")
        prediction = result

    st.success(prediction)


if __name__ == '__main__':
    main()