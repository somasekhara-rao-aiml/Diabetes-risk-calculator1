
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# Page settings
st.set_page_config(
    page_title="Diabetes Risk Screening Assistant",
    page_icon="🩺",
    layout="wide"
)

# Application heading
st.title("🩺 Diabetes Risk Screening Assistant")

st.write(
    "Enter your health values to see the model's "
    "estimated diabetes probability."
)

# Load trained models
logistic_model = joblib.load("logistic_model.pkl")
forest_model = joblib.load("random_forest_model.pkl")

# User inputs
st.subheader("Enter Your Details")

col1, col2 = st.columns(2)

with col1:
    glucose = st.number_input(
        "Glucose",
        min_value=0.0,
        value=120.0
    )

    bmi = st.number_input(
        "BMI",
        min_value=0.0,
        value=25.0
    )

with col2:
    age = st.number_input(
        "Age",
        min_value=1,
        value=30
    )

    bp = st.number_input(
        "Blood Pressure",
        min_value=0.0,
        value=70.0
    )

# Model selection
model_name = st.selectbox(
    "Select Machine Learning Model",
    ["Logistic Regression", "Random Forest"]
)

# Prediction button
if st.button("Calculate Diabetes Risk", type="primary"):

    # Prepare input data
    data = pd.DataFrame(
        [[glucose, bmi, age, bp]],
        columns=[
            "Glucose",
            "BMI",
            "Age",
            "BloodPressure"
        ]
    )

    # Select model
    if model_name == "Logistic Regression":
        model = logistic_model
    else:
        model = forest_model

    # Prediction
    prediction = model.predict(data)[0]

    # Get probability for class 1
    classes = list(model.classes_)
    positive_index = classes.index(1)

    probability = (
        model.predict_proba(data)[0][positive_index] * 100
    )

    # Prediction results
    st.divider()
    st.subheader("Prediction Results")

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        st.metric(
            "Estimated Diabetes Probability",
            f"{probability:.2f}%"
        )

    with result_col2:
        if prediction == 1:
            st.error("HIGH RISK")
        else:
            st.success("LOW RISK")

    st.caption(
        "Risk category is based on the selected model's "
        "predicted class, not a clinically validated threshold."
    )

    # Donut chart
    st.divider()
    st.subheader("1. Diabetes Probability")

    donut_data = pd.DataFrame({
        "Category": [
            "Estimated probability",
            "Remaining probability"
        ],
        "Percentage": [
            probability,
            100 - probability
        ]
    })

    fig1 = px.pie(
        donut_data,
        names="Category",
        values="Percentage",
        hole=0.65,
        title="Estimated Probability Distribution"
    )

    fig1.update_traces(
        textinfo="percent",
        textposition="inside"
    )

    fig1.update_layout(
        showlegend=True,
        margin=dict(
            t=50,
            b=20,
            l=10,
            r=10
        )
    )

    st.plotly_chart(
        fig1,
        use_container_width=True
    )

# Disclaimer
st.divider()

st.warning(
    "Educational project only. This application does not "
    "provide a medical diagnosis. Consult a qualified "
    "healthcare professional for medical advice."
)
