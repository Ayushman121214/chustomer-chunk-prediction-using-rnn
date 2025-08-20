import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow import keras

# Load the trained model
model = keras.models.load_model("model.h5")

st.title("Customer Churn Prediction App")

# Input fields
geography = st.selectbox("Geography", ["France", "Spain", "Germany"])
gender = st.selectbox("Gender", ["Male", "Female"])
age = st.number_input("Age", min_value=18, max_value=100, value=30)
balance = st.number_input("Balance", min_value=0.0, value=50000.0)
credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=600)
estimated_salary = st.number_input("Estimated Salary", min_value=0.0, value=50000.0)
tenure = st.slider("Tenure (years)", 0, 10, 5)
num_of_products = st.slider("Number of Products", 1, 4, 1)
has_credit_card = st.selectbox("Has Credit Card", ["Yes", "No"])
is_active_member = st.selectbox("Is Active Member", ["Yes", "No"])

# Encoding categorical features exactly as training
# Geography One-Hot Encoding (France, Spain, Germany)
geography_map = {
    "France": [1, 0, 0],
    "Spain": [0, 1, 0],
    "Germany": [0, 0, 1]
}
geo_encoded = geography_map[geography]

# Gender Binary Encoding
gender_encoded = 1 if gender == "Male" else 0

# Credit Card Encoding
credit_card_encoded = 1 if has_credit_card == "Yes" else 0

# Active Member Encoding
active_member_encoded = 1 if is_active_member == "Yes" else 0

# Create input array (same order as model training)
input_data = np.array([[credit_score, gender_encoded, age, tenure, balance,
                        num_of_products, credit_card_encoded, active_member_encoded,
                        estimated_salary] + geo_encoded])

# Prediction
if st.button("Predict Churn"):
    prediction = model.predict(input_data)
    churn_prob = prediction[0][0]

    if churn_prob > 0.5:
        st.error(f" Customer is likely to churn (Probability: {churn_prob:.2f})")
    else:
        st.success(f"Customer is not likely to churn (Probability: {churn_prob:.2f})")
