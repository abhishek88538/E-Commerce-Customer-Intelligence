"""
Streamlit Multi-page Dashboard Entry Point.
Business intelligence dashboard for the E-Commerce Customer Intelligence System.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

st.set_page_config(
    page_title="E-Commerce Customer Intelligence",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        text-align: center;
    }
    .main-header h1 {
        color: #e94560;
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0;
    }
    .main-header p {
        color: #a8b2d8;
        margin: 0.5rem 0 0 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #1e1e3a, #2d2d5e);
        border-radius: 10px;
        padding: 1.2rem;
        border-left: 4px solid #e94560;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    .stMetric label { color: #a8b2d8 !important; }
    .stMetric [data-testid="stMetricValue"] { color: #ffffff !important; font-size: 1.8rem !important; }
    .sidebar .sidebar-content { background: #1a1a2e; }
    div[data-testid="stSidebar"] { background: linear-gradient(180deg, #1a1a2e, #16213e); }
    div[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
    .stSelectbox label, .stSlider label { color: #a8b2d8 !important; }
    div[data-testid="stMetric"] { background: #1e1e3a; border-radius: 8px; padding: 1rem; }
    .block-container { padding-top: 1rem; }
</style>
""", unsafe_allow_html=True)

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🛒 E-Commerce Customer Intelligence</h1>
    <p>AI-Powered Churn Prediction • Purchase Probability • Product Recommendations</p>
</div>
""", unsafe_allow_html=True)

# ── Navigation ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/bar-chart.png", width=60)
    st.markdown("### Navigation")
    page = st.radio(
        "Go to",
        ["🏠 Main App (Business Overview)", "⚠️ Churn Analysis", "🎯 Recommendations"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("**Data Source**")
    data_source = st.selectbox(
        "Dataset",
        ["Kaggle E-Commerce Behavior", "UCI Online Retail II", "Combined"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.caption("v1.0.0 | Data Scientist Portfolio Project")

# ── Route to pages ─────────────────────────────────────────────────────────────
if "Business Overview" in page or "Main App" in page:
    from dashboard.pages import overview
    overview.render()
elif page == "⚠️ Churn Analysis":
    from dashboard.pages import churn_analysis
    churn_analysis.render()
elif page == "🎯 Recommendations":
    from dashboard.pages import recommendations
    recommendations.render()
