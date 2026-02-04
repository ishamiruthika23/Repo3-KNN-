import streamlit as st
import numpy as np
import pickle
import os

# ----------------------------------
# Load model and scaler
# ----------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = pickle.load(open(os.path.join(BASE_DIR, "knn_model.pkl"), "rb"))
scaler = pickle.load(open(os.path.join(BASE_DIR, "scaler.pkl"), "rb"))

# ----------------------------------
# Streamlit UI
# ----------------------------------
st.set_page_config(page_title="Cancer Prediction (KNN)", layout="centered")

st.title("🧬 Cancer Prediction using KNN")
st.write("Enter patient details to predict cancer risk")

# ----------------------------------
# Input fields
# ----------------------------------
age = st.number_input("Age", min_value=1, step=1, format="%d")

gender = st.selectbox("Gender", ["Male", "Female"])
smoking = st.selectbox("Smoking", ["Yes", "No"])

bmi = st.number_input("BMI", value=0.0)
genetic_risk = st.number_input("Genetic Risk", value=0.0)

physical_activity = st.selectbox("Physical Activity", ["Yes", "No"])
alcohol_intake = st.selectbox("Alcohol Intake", ["Yes", "No"])
cancer_history = st.selectbox("Cancer History", ["Available", "Not Available"])

# ----------------------------------
# Encode categorical values
# ----------------------------------
gender_val = 1 if gender == "Male" else 0
smoking_val = 1 if smoking == "Yes" else 0
physical_activity_val = 1 if physical_activity == "Yes" else 0
alcohol_intake_val = 1 if alcohol_intake == "Yes" else 0
cancer_history_val = 1 if cancer_history == "Available" else 0

# ----------------------------------
# Combine features (ORDER MATTERS!)
# Must match training data order
# ----------------------------------
features = [
    age,
    gender_val,
    smoking_val,
    bmi,
    genetic_risk,
    physical_activity_val,
    alcohol_intake_val,
    cancer_history_val
]

# ----------------------------------
# Prediction
# ----------------------------------
if st.button("Predict"):
    input_data = np.array(features).reshape(1, -1)
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)

    if prediction[0] == 1 or prediction[0] == "M":
        st.error("⚠️ Cancer Detected")
    else:
        st.success("✅ No Cancer Detected")