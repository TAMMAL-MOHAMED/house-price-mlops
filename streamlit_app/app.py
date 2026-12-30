import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
st.set_page_config(page_title="House Price Predictor", layout="centered")
st.title("House Price Predictor")

# ── API health banner ─────────────────────────────────────────────────────────
try:
    health = requests.get(f"{API_URL}/health", timeout=3).json()
    st.success(f"API Healthy | Model: `{health['model_source']}`")
except Exception:
    st.error(f"API offline at `{API_URL}`. Run `docker compose up`.")
    st.stop()

# ── Sidebar inputs ────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("House Features")
    sqft = st.slider("Living Area (sqft)", 500, 6000, 1800, step=50)
    bedrooms = st.number_input("Bedrooms", 1, 10, 3)
    bathrooms = st.number_input("Bathrooms", 0.5, 10.0, 2.0, step=0.5)
    location = st.selectbox("Location", ["Urban", "Suburb", "Downtown", "Rural", "Waterfront"], index=1)
    year_built = st.slider("Year Built", 1900, 2026, 2005)
    condition = st.selectbox("Condition", ["Fair", "Good", "Excellent"], index=1)
    predict_btn = st.button("Predict Price", type="primary", use_container_width=True)

# ── Prediction call ───────────────────────────────────────────────────────────
if predict_btn:
    payload = {
        "sqft": sqft, "bedrooms": int(bedrooms), "bathrooms": float(bathrooms),
        "location": location, "year_built": year_built, "condition": condition,
    }
    res = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
    if res.status_code == 200:
        data = res.json()
        st.metric("Predicted Price", f"${data['predicted_price']:,.0f}")
        st.caption(f"Source: `{data['model_source']}` | Latency: `{data['latency_ms']} ms`")
    else:
        st.error(f"Error {res.status_code}: {res.text}")
