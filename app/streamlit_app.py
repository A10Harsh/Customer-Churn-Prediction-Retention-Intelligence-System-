"""Launch with: streamlit run app/streamlit_app.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from app.client import APIClient, DashboardAPIError  # noqa: E402
from app.config import DashboardSettings  # noqa: E402
from app.data import cached_read  # noqa: E402
from app.pages import (  # noqa: E402
    churn_prediction,
    customer_explorer,
    executive_overview,
    model_monitoring,
    model_performance,
    retention_actions,
    risk_explainability,
)

st.set_page_config(
    page_title="Customer Retention Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="auto",
)
load_dotenv(override=False)

st.markdown(
    """
    <style>
    .stApp {background: #f6f8fa; color: #233247;}
    [data-testid="stSidebar"] {background: #eaf0f2; border-right: 1px solid #dce4e8;}
    h1, h2, h3 {color: #1e3347; letter-spacing: -.025em;}
    div[data-testid="stMetric"] {background: white; border: 1px solid #e0e7eb;
      border-radius: 10px; padding: 16px 18px; min-height: 112px;}
    div[data-testid="stMetricLabel"] {font-weight: 600;}
    div[data-testid="stMetricValue"] {color: #183d4b;}
    @media (max-width: 700px) {
      div[data-testid="stMetric"] {min-height: auto;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)

try:
    settings = DashboardSettings.load()
except ValueError as exc:
    st.error(f"Dashboard configuration error: {exc}")
    st.stop()

PAGES = {
    "Executive Overview": executive_overview,
    "Customer Explorer": customer_explorer,
    "Churn Prediction": churn_prediction,
    "Risk Explainability": risk_explainability,
    "Retention Actions": retention_actions,
    "Model Performance": model_performance,
    "Model Monitoring": model_monitoring,
}

with st.sidebar:
    st.markdown("### ◈ Retention intelligence")
    st.caption("Customer risk and decision support")
    page = st.radio("Navigate", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.caption("API connectivity")

with APIClient(settings) as client:
    try:
        readiness = cached_read(
            st.session_state, "readiness", client.readiness, ttl_seconds=5
        )
        connected = readiness.get("status") == "ready"
    except DashboardAPIError:
        connected = False
    with st.sidebar:
        if connected:
            st.success("FastAPI ready")
        else:
            st.error("FastAPI unavailable")
        st.caption(
            "Recommendations are read-only unless the owner explicitly enables "
            "manual generation."
        )
    if not connected:
        st.warning(
            "Connect to the FastAPI service to view customer data. "
            "No predictions or recommendations were triggered."
        )
    PAGES[page](client)
