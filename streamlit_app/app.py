"""
Streamlit prediction dashboard.

This is the front-end of the house price prediction system.
It calls the FastAPI backend for predictions and displays results.

Full implementation in Chapter 10 (Deployment).
Current state: skeleton with placeholder UI.
"""

import streamlit as st

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="centered",
)

st.title("🏠 House Price Predictor")
st.markdown(
    """
    This dashboard will allow you to input house features and get a
    predicted price from the trained ML model via the FastAPI backend.

    **Status:** Full UI implemented in Chapter 10.
    """
)

st.info(
    "ℹ️ The prediction form and API integration will be built in Chapter 10 "
    "when we containerize and deploy the full system."
)