import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------- Page setup
st.set_page_config(
    page_title="Diabetes Risk Screening Assistant",
    page_icon="🩺",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1150px;}
    .hero {
        background: linear-gradient(120deg, #0f766e 0%, #0e7490 100%);
        padding: 1.6rem 1.8rem; border-radius: 16px; color: white;
        margin-bottom: 1.2rem;
    }
    .hero h1 {margin: 0; font-size: 2rem; color: white;}
    .hero p {margin: .4rem 0 0 0; opacity: .92;}
    div[data-testid="stMetric"] {
        background: rgba(15,118,110,.08); border-radius: 12px; padding: .8rem 1rem;
    }
    </style>
    <div class="hero">
        <h1>🩺 Diabetes Risk Screening Assistant</h1>
        <p>Machine-learning risk estimate (Pima Indians Diabetes Database) with
        interactive graphs.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

FEATURES = ["Glucose", "BMI", "Age", "BloodPressure"]

# Approximate averages of the Pima dataset (zeros treated as missing).
POP_AVG = {"Glucose": 121.7, "BMI": 32.5, "Age": 33.2, "BloodPressure": 72.4}
# Commonly used reference limits for the "healthy range" comparison.
REF_LIMIT = {"Glucose": 140, "BMI": 30, "Age": 45, "BloodPressure": 80}


# ------------------------------------------------------------- Load models
@st.cache_resource
def load_models():
    return {
        "Logistic Regression": joblib.load("logistic_model.pkl"),
        "Random Forest": joblib.load("random_forest_model.pkl"),
    }


models = load_models()


def risk_probability(model, frame: pd.DataFrame) -> float:
    """Return P(diabetes) in percent for every row of `frame`."""
    idx = list(model.classes_).index(1)
    return model.predict_proba(frame)[:, idx] * 100


def risk_band(p: float):
    if p < 30:
        return "LOW RISK", "#16a34a"
    if p < 60:
        return "MODERATE RISK", "#f59e0b"
    return "HIGH RISK", "#dc2626"


# ------------------------------------------------------------------ Sidebar
with st.sidebar:
    st.header("Enter Your Details")
    glucose = st.slider("Glucose (mg/dL)", 40, 250, 120)
    bmi = st.slider("BMI", 10.0, 60.0, 25.0, step=0.1)
    age = st.slider("Age (years)", 1, 100, 30)
    bp = st.slider("Blood Pressure (mm Hg)", 30, 140, 70)
    model_name = st.selectbox("Primary model", list(models.keys()))
    st.caption("Move the sliders — all graphs update instantly.")

user = pd.DataFrame([[glucose, bmi, age, bp]], columns=FEATURES)

# ---------------------------------------------------------------- Predictions
probs = {name: float(risk_probability(m, user)[0]) for name, m in models.items()}
main_prob = probs[model_name]
label, color = risk_band(main_prob)

# ------------------------------------------------------------ Top-level cards
c1, c2, c3 = st.columns([1.2, 1, 1])
c1.metric("Estimated Diabetes Probability", f"{main_prob:.2f}%")
c2.metric("Risk Category", label)
c3.metric("Models Agree?", "Yes" if (probs["Logistic Regression"] >= 50)
          == (probs["Random Forest"] >= 50) else "No")

# ---------------------------------------------------------------------- Tabs
tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Risk Gauge", "⚖️ Model Comparison", "👤 You vs Average", "📈 What-if Analysis"]
)

# --- Tab 1: gauge
with tab1:
    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=main_prob,
            number={"suffix": "%", "font": {"size": 48}},
            title={"text": f"{model_name} — risk of diabetes"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color, "thickness": 0.3},
                "steps": [
                    {"range": [0, 30], "color": "rgba(22,163,74,.25)"},
                    {"range": [30, 60], "color": "rgba(245,158,11,.25)"},
                    {"range": [60, 100], "color": "rgba(220,38,38,.25)"},
                ],
                "threshold": {"line": {"color": "black", "width": 3},
                              "thickness": 0.8, "value": 50},
            },
        )
    )
    gauge.update_layout(height=380, margin=dict(t=70, b=10, l=30, r=30))
    st.plotly_chart(gauge, use_container_width=True, config={"displayModeBar": False})
    st.caption("Green < 30% · Amber 30–60% · Red > 60%. Black line = 50% decision threshold.")

# --- Tab 2: model comparison
with tab2:
    comp = pd.DataFrame({"Model": list(probs.keys()), "Probability (%)": list(probs.values())})
    fig = px.bar(
        comp, x="Model", y="Probability (%)", text="Probability (%)",
        color="Model", color_discrete_sequence=["#0f766e", "#0e7490"],
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.add_hline(y=50, line_dash="dash", line_color="gray",
                  annotation_text="50% threshold")
    fig.update_layout(yaxis_range=[0, 110], height=420, showlegend=False,
                      margin=dict(t=20, b=10))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    rf = models["Random Forest"]
    try:
        importances = rf.named_steps["model"].feature_importances_
        imp = pd.DataFrame({"Feature": FEATURES, "Importance": importances}).sort_values("Importance")
        fig2 = px.bar(imp, x="Importance", y="Feature", orientation="h",
                      title="Random Forest — feature importance",
                      color_discrete_sequence=["#0f766e"])
        fig2.update_layout(height=320, margin=dict(t=50, b=10))
        st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})
    except Exception:
        pass

# --- Tab 3: you vs average
with tab3:
    ratio = pd.DataFrame({
        "Feature": FEATURES,
        "You": [glucose, bmi, age, bp],
        "Dataset average": [POP_AVG[f] for f in FEATURES],
    })
    long = ratio.melt(id_vars="Feature", var_name="Group", value_name="Value")
    fig = px.bar(long, x="Feature", y="Value", color="Group", barmode="group",
                 text_auto=".1f",
                 color_discrete_map={"You": "#0f766e", "Dataset average": "#94a3b8"})
    fig.update_layout(height=420, margin=dict(t=20, b=10), legend_title_text="")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    notes = []
    if glucose >= 140: notes.append("glucose is on the high side")
    if bmi >= 30: notes.append("BMI is in the obese range")
    if bp >= 80: notes.append("blood pressure is above 80 mm Hg")
    if age >= 45: notes.append("age is a higher-risk group")
    if notes:
        st.info("Factors pushing your risk up: " + ", ".join(notes) + ".")
    else:
        st.success("None of your inputs cross the common reference limits.")

# --- Tab 4: what-if
with tab4:
    st.write("How the predicted risk changes if **one** value varies and the rest stay as entered.")
    feat = st.radio("Vary:", FEATURES, horizontal=True)
    ranges = {"Glucose": (40, 250), "BMI": (10, 60), "Age": (18, 90), "BloodPressure": (30, 140)}
    lo, hi = ranges[feat]
    grid = pd.DataFrame([user.iloc[0].to_dict()] * 60)
    grid[feat] = [lo + i * (hi - lo) / 59 for i in range(60)]

    fig = go.Figure()
    for name, m in models.items():
        fig.add_trace(go.Scatter(x=grid[feat], y=risk_probability(m, grid),
                                 mode="lines", name=name, line=dict(width=3)))
    fig.add_trace(go.Scatter(x=[user.iloc[0][feat]], y=[main_prob], mode="markers",
                             name="You", marker=dict(size=14, color="#dc2626",
                                                     line=dict(width=2, color="white"))))
    fig.add_hline(y=50, line_dash="dash", line_color="gray")
    fig.update_layout(xaxis_title=feat, yaxis_title="Diabetes probability (%)",
                      yaxis_range=[0, 100], height=430, margin=dict(t=20, b=10),
                      legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

# ---------------------------------------------------------------- Footer
st.divider()
st.caption("This probability is a machine learning model estimate, not a confirmed medical diagnosis.")
st.warning(
    "Educational project only. This application does not provide a medical diagnosis. "
    "Consult a qualified healthcare professional for medical advice."
)
