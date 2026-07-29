import streamlit as st
import pandas as pd
import joblib


# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)


# =========================
# TITLE
# =========================

st.title("📊 Customer Churn Prediction")

st.write(
    "Predict whether a customer is likely to leave the service."
)



# =========================
# LOAD MODEL
# =========================

@st.cache_resource
def load_model():

    return joblib.load("churn_model.pkl")


model = load_model()



# =========================
# INPUTS
# =========================

st.sidebar.header("Customer Information")


gender = st.sidebar.selectbox(
    "Gender",
    ["Male", "Female"]
)


senior = st.sidebar.selectbox(
    "Senior Citizen",
    [0,1]
)


partner = st.sidebar.selectbox(
    "Partner",
    ["Yes","No"]
)


dependents = st.sidebar.selectbox(
    "Dependents",
    ["Yes","No"]
)


tenure = st.sidebar.number_input(
    "Tenure Months",
    0,
    100,
    12
)


phone = st.sidebar.selectbox(
    "Phone Service",
    ["Yes","No"]
)


multiple_lines = st.sidebar.selectbox(
    "Multiple Lines",
    ["Yes","No","No phone service"]
)


internet = st.sidebar.selectbox(
    "Internet Service",
    ["DSL","Fiber optic","No"]
)


security = st.sidebar.selectbox(
    "Online Security",
    ["Yes","No","No internet service"]
)


backup = st.sidebar.selectbox(
    "Online Backup",
    ["Yes","No","No internet service"]
)


device = st.sidebar.selectbox(
    "Device Protection",
    ["Yes","No","No internet service"]
)


support = st.sidebar.selectbox(
    "Tech Support",
    ["Yes","No","No internet service"]
)


stream_tv = st.sidebar.selectbox(
    "Streaming TV",
    ["Yes","No","No internet service"]
)


stream_movies = st.sidebar.selectbox(
    "Streaming Movies",
    ["Yes","No","No internet service"]
)


contract = st.sidebar.selectbox(
    "Contract",
    [
        "Month-to-month",
        "One year",
        "Two year"
    ]
)


paperless = st.sidebar.selectbox(
    "Paperless Billing",
    ["Yes","No"]
)


payment = st.sidebar.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)


monthly = st.sidebar.number_input(
    "Monthly Charges",
    0.0,
    value=70.0
)


total = st.sidebar.number_input(
    "Total Charges",
    0.0,
    value=1000.0
)



# =========================
# CREATE DATA
# =========================


input_data = pd.DataFrame({

    "Count":[1],

    "Country":["United States"],

    "State":["California"],

    "City":["Los Angeles"],

    "Zip Code":[90001],

    "Lat Long":["34.05,-118.24"],

    "Latitude":[34.05],

    "Longitude":[-118.24],


    "Gender":[gender],

    "Senior Citizen":[senior],

    "Partner":[partner],

    "Dependents":[dependents],

    "Tenure Months":[tenure],

    "Phone Service":[phone],

    "Multiple Lines":[multiple_lines],

    "Internet Service":[internet],

    "Online Security":[security],

    "Online Backup":[backup],

    "Device Protection":[device],

    "Tech Support":[support],

    "Streaming TV":[stream_tv],

    "Streaming Movies":[stream_movies],

    "Contract":[contract],

    "Paperless Billing":[paperless],

    "Payment Method":[payment],

    "Monthly Charges":[monthly],

    "Total Charges":[total],


    "CLTV":[5000],

    "Churn Score":[50],

    "Churn Reason":["Unknown"]

})



# =========================
# ENCODING
# =========================


encode = {

    "No":0,
    "Yes":1,

    "Male":1,
    "Female":0,

    "United States":0,

    "California":0,

    "Los Angeles":0,

    "DSL":0,

    "Fiber optic":1,

    "No phone service":2,

    "No internet service":2,

    "Month-to-month":0,

    "One year":1,

    "Two year":2,

    "Electronic check":0,

    "Mailed check":1,

    "Bank transfer (automatic)":2,

    "Credit card (automatic)":3,

    "Unknown":0

}



for col in input_data.columns:

    if input_data[col].dtype == "object":

        input_data[col] = (
            input_data[col]
            .map(encode)
            .fillna(0)
        )



# =========================
# MATCH MODEL FEATURES
# =========================


try:

    required_columns = model.feature_names_in_


    for col in required_columns:

        if col not in input_data.columns:

            input_data[col] = 0


    input_data = input_data[
        required_columns
    ]


except Exception:

    pass



# =========================
# PREDICT
# =========================


if st.button("Predict Churn"):


    try:

        prediction = model.predict(
            input_data
        )


        # Probability handling

        churn_probability = 0


        if hasattr(model,"predict_proba"):


            probability = model.predict_proba(
                input_data
            )


            if probability.shape[1] == 2:

                churn_probability = (
                    probability[0][1] * 100
                )


            else:

                churn_probability = (
                    probability[0][0] * 100
                )



        if prediction[0] == 1:


            st.error(
                "⚠️ Customer is likely to churn"
            )


        else:


            st.success(
                "✅ Customer is likely to stay"
            )


        st.metric(
            "Churn Probability",
            f"{churn_probability:.2f}%"
        )


    except Exception as e:


        st.error(
            f"Prediction Error: {e}"
        )



# =========================
# FOOTER
# =========================

st.markdown("---")

st.caption(
    "Machine Learning Model: Random Forest Classifier"
)