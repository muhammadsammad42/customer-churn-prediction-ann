import streamlit as st
import tensorflow as tf
import pandas as pd
import pickle

st.set_page_config(page_title="ChurnGuard AI", page_icon="📉", layout="wide")

st.markdown(
    """
    <style>
        :root {
            --bg: #07111f;
            --panel: #0e1b2e;
            --panel-2: #13243d;
            --accent: #4f8cff;
            --accent-2: #22c55e;
            --warning: #ffb703;
            --text: #f8fafc;
            --muted: #9fb0c9;
        }
        .stApp {
            background: linear-gradient(135deg, #07111f 0%, #0f1f35 100%);
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
        .hero-card {
            background: linear-gradient(135deg, rgba(79,140,255,0.18), rgba(34,197,94,0.12));
            border: 1px solid rgba(255,255,255,0.12);
            border-radius: 20px;
            padding: 1.4rem 1.4rem;
            margin-bottom: 1rem;
            box-shadow: 0 10px 30px rgba(0,0,0,0.25);
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 800;
            color: var(--text);
            margin-bottom: 0.2rem;
        }
        .hero-subtitle {
            color: var(--muted);
            font-size: 1rem;
        }
        .result-card {
            background: rgba(255,255,255,0.06);
            border: 1px solid rgba(255,255,255,0.12);
            border-radius: 18px;
            padding: 1rem 1.2rem;
            margin-top: 0.8rem;
        }
        .stButton > button {
            background: linear-gradient(90deg, #4f8cff, #4f46e5);
            color: white;
            border: none;
            border-radius: 10px;
            padding: 0.55rem 1.1rem;
            font-weight: 700;
        }
        .stButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 16px rgba(79,140,255,0.25);
        }
        div[data-testid="stMetric"] {
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(255,255,255,0.11);
            border-radius: 14px;
            padding: 0.6rem 0.8rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Load the trained model
model = tf.keras.models.load_model("model.h5")

# Load the encoders and scaler
with open("label_encoder_gender.pkl", "rb") as file:
    label_encoder_gender = pickle.load(file)

with open("onehot_encoder_geo.pkl", "rb") as file:
    onehot_encoder_geo = pickle.load(file)

with open("scaler.pkl", "rb") as file:
    scaler = pickle.load(file)

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">Customer Churn Prediction</div>
        <div class="hero-subtitle">A polished, AI-powered experience to estimate whether a customer is likely to leave.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

left_col, right_col = st.columns([1.2, 0.8])
with left_col:
    st.markdown("### Enter customer details")
    st.caption("Use the form below to simulate a customer profile and get an instant churn risk score.")

with right_col:
    st.markdown("### Why it matters")
    st.info("High-risk customers can be targeted with retention offers, loyalty rewards, or proactive support.")

with st.form("churn_form"):
    col1, col2 = st.columns(2)

    with col1:
        geography = st.selectbox("Geography", onehot_encoder_geo.categories_[0], key="geo")
        gender = st.selectbox("Gender", label_encoder_gender.classes_, key="gender")
        age = st.slider("Age", 18, 92, 35, key="age")
        balance = st.number_input("Balance", min_value=0.0, value=120000.0, step=5000.0, key="balance")
        credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=650, step=1, key="credit")

    with col2:
        estimated_salary = st.number_input("Estimated Salary", min_value=0.0, value=100000.0, step=5000.0, key="salary")
        tenure = st.slider("Tenure", 0, 10, 3, key="tenure")
        num_of_products = st.slider("Number of Products", 1, 4, 2, key="products")
        has_cr_card = st.selectbox("Has Credit Card", [0, 1], key="crcard")
        is_active_member = st.selectbox("Is Active Member", [0, 1], key="active")

    submitted = st.form_submit_button("Predict Churn Risk", use_container_width=True)

if submitted:
    input_data = pd.DataFrame(
        {
            "CreditScore": [credit_score],
            "Gender": [label_encoder_gender.transform([gender])[0]],
            "Age": [age],
            "Tenure": [tenure],
            "Balance": [balance],
            "NumOfProducts": [num_of_products],
            "HasCrCard": [has_cr_card],
            "IsActiveMember": [is_active_member],
            "EstimatedSalary": [estimated_salary],
        }
    )

    geo_encoded = onehot_encoder_geo.transform([[geography]]).toarray()
    geo_encoded_df = pd.DataFrame(geo_encoded, columns=onehot_encoder_geo.get_feature_names_out(["Geography"]))

    input_data = pd.concat([input_data.reset_index(drop=True), geo_encoded_df], axis=1)
    input_data_scaled = scaler.transform(input_data)

    prediction = model.predict(input_data_scaled)
    prediction_proba = float(prediction[0][0])

    st.markdown("<div class='result-card'>", unsafe_allow_html=True)
    st.markdown(f"### Prediction Result")
    st.markdown(f"The churn probability is <b>{prediction_proba * 100:.1f}%</b>", unsafe_allow_html=True)

    st.progress(prediction_proba)

    metric_col1, metric_col2 = st.columns(2)
    with metric_col1:
        st.metric("Risk Score", f"{prediction_proba * 100:.1f}%")
    with metric_col2:
        st.metric("Outcome", "Likely to churn" if prediction_proba > 0.5 else "Likely to stay")

    if prediction_proba > 0.5:
        st.error("⚠️ This customer appears likely to churn. Retention actions may be valuable.")
    else:
        st.success("✅ This customer looks stable and less likely to leave.")

    st.markdown("</div>", unsafe_allow_html=True)
