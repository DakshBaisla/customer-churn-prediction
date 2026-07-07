"""
app.py — Customer Churn Prediction Streamlit App

Loads the trained RandomForest model + label encoders (produced by
train_model.py) and lets the user enter a customer's details to predict
whether that customer is likely to churn.
"""

import pickle

import pandas as pd
import streamlit as st

MODEL_PATH = "customer_churn_model.pkl"
ENCODERS_PATH = "encoders.pkl"


# ----------------------------------------------------------------------
# Cached loaders — run once per session, not on every interaction
# ----------------------------------------------------------------------
@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        model_data = pickle.load(f)
    return model_data["model"], model_data["features_names"]


@st.cache_resource
def load_encoders():
    with open(ENCODERS_PATH, "rb") as f:
        encoders = pickle.load(f)
    return encoders


model, feature_names = load_model()
encoders = load_encoders()


# ----------------------------------------------------------------------
# Page setup
# ----------------------------------------------------------------------
st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉", layout="centered")

st.title("📉 Customer Churn Prediction")
st.write(
    "Fill in the customer's details below and click **Predict** to find out "
    "whether the customer is likely to churn."
)

st.divider()

# ----------------------------------------------------------------------
# Input form
# ----------------------------------------------------------------------
with st.form("churn_form"):
    st.subheader("Customer Demographics")
    col1, col2, col3 = st.columns(3)
    with col1:
        gender = st.selectbox("Gender", encoders["gender"].classes_)
    with col2:
        senior_citizen = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    with col3:
        partner = st.selectbox("Partner", encoders["Partner"].classes_)

    dependents = st.selectbox("Dependents", encoders["Dependents"].classes_)

    st.subheader("Account Information")
    col4, col5, col6 = st.columns(3)
    with col4:
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12, step=1)
    with col5:
        monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, value=70.0, step=0.5)
    with col6:
        total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=840.0, step=0.5)

    contract = st.selectbox("Contract", encoders["Contract"].classes_)
    paperless_billing = st.selectbox("Paperless Billing", encoders["PaperlessBilling"].classes_)
    payment_method = st.selectbox("Payment Method", encoders["PaymentMethod"].classes_)

    st.subheader("Services Subscribed")
    col7, col8 = st.columns(2)
    with col7:
        phone_service = st.selectbox("Phone Service", encoders["PhoneService"].classes_)
        multiple_lines = st.selectbox("Multiple Lines", encoders["MultipleLines"].classes_)
        internet_service = st.selectbox("Internet Service", encoders["InternetService"].classes_)
        online_security = st.selectbox("Online Security", encoders["OnlineSecurity"].classes_)
    with col8:
        online_backup = st.selectbox("Online Backup", encoders["OnlineBackup"].classes_)
        device_protection = st.selectbox("Device Protection", encoders["DeviceProtection"].classes_)
        tech_support = st.selectbox("Tech Support", encoders["TechSupport"].classes_)
        streaming_tv = st.selectbox("Streaming TV", encoders["StreamingTV"].classes_)

    streaming_movies = st.selectbox("Streaming Movies", encoders["StreamingMovies"].classes_)

    submitted = st.form_submit_button("🔮 Predict", use_container_width=True)


# ----------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------
if submitted:
    input_data = {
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
        "TotalCharges": total_charges,
    }

    input_df = pd.DataFrame([input_data])

    # Encode categorical columns using the saved encoders (same as training)
    for column, encoder in encoders.items():
        if column in input_df.columns:
            input_df[column] = encoder.transform(input_df[column])

    # Ensure column order matches what the model was trained on
    input_df = input_df[feature_names]

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]  # probability of churn (class 1)

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(f"⚠️ This customer is **likely to churn**. (Churn probability: {probability:.1%})")
    else:
        st.success(f"✅ This customer is **likely to stay**. (Churn probability: {probability:.1%})")

    st.progress(float(probability))
    st.caption(f"Model confidence — churn probability: {probability:.1%}")

st.divider()
st.caption("Model: Random Forest Classifier trained on the Telco Customer Churn dataset.")
