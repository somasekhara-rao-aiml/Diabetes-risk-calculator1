
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# Page settings
st.set_page_config(
    page_title="Diabetes Risk Screening Assistant",
    page_icon="🩺",
    layout="centered"
)

# Heading
st.title("🩺 Diabetes Risk Screening Assistant")

st.write(
    "Enter your details to calculate the estimated "
    "diabetes probability."
)

# Load models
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
    "Select Model",
    ["Logistic Regression", "Random Forest"]
)

# Prediction
if st.button("Calculate Diabetes Risk", type="primary"):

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

    # Calculate probability
    classes = list(model.classes_)
    positive_index = classes.index(1)

    probability = (
        model.predict_proba(data)[0][positive_index] * 100
    )

    prediction = model.predict(data)[0]

    # Results
    st.divider()
    st.subheader("Prediction Results")

    st.metric(
        "Estimated Diabetes Probability",
        f"{probability:.2f}%"
    )

    if prediction == 1:
        st.error("HIGH RISK")
    else:
        st.success("LOW RISK")

    # Small probability donut chart
    st.subheader("Probability Graph")

    donut_data = pd.DataFrame({
        "Category": ["Probability", "Remaining"],
        "Percentage": [
            probability,
            100 - probability
        ]
    })

    fig = px.pie(
        donut_data,
        names="Category",
        values="Percentage",
        hole=0.7
    )

    fig.update_traces(
        textinfo="none",
        hovertemplate="%{label}: %{value:.2f}%"
    )

    fig.update_layout(
        height=250,
        width=300,
        showlegend=True,
        margin=dict(t=10, b=10, l=10, r=10)
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False}
    )

    st.caption(
        "This probability is a machine learning model estimate, "
        "not a confirmed medical diagnosis."
    )

# Disclaimer
st.divider()

st.warning(
    "Educational project only. This application does not "
    "provide a medical diagnosis. Consult a qualified "
    "healthcare professional for medical advice."
)
