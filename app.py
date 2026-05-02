import streamlit as st
import joblib
import numpy as np

# Load model and scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

# Title
st.title("Customer Churn Prediction")

st.write("Enter customer details below:")

# User Inputs
gender = st.selectbox("Gender", ["Male", "Female"])

tenure = st.number_input(
    "Tenure (Months)",
    min_value=0,
    max_value=100,
    value=12
)

monthly_charges = st.number_input(
    "Monthly Charges",
    min_value=0.0,
    max_value=1000.0,
    value=50.0
)

# Convert gender
gender_value = 1 if gender == "Female" else 0

# Prediction
if st.button("Predict Churn"):

    input_data = np.array([[gender_value, tenure, monthly_charges]])

    input_data = scaler.transform(input_data)

    prediction = model.predict(input_data)

    probability = model.predict_proba(input_data)

    if prediction[0] == 1:
        st.error("Customer is likely to churn.")
    else:
        st.success("Customer is likely to stay.")

    st.subheader("Prediction Confidence")

    st.success(f"Stay Probability: {round(probability[0][0] * 100, 2)}%")
    st.error(f"Churn Probability: {round(probability[0][1] * 100, 2)}%")