"""
ThreatLens ML — Explainable Machine Learning for Network Intrusion Detection.

Streamlit laboratory (Carbon-inspired light theme). Nine pages:
Overview, Dataset Explorer, EDA, Model Training, Model Comparison,
Prediction Playground, Explainability, Monitoring, Documentation.

Run:  streamlit run app.py
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

from src.ui import state
from src.ui.theme import apply_theme, badge, data_source_badge
from src.ui.pages_data import (
    page_overview,
    page_dataset_explorer,
    page_eda,
    page_documentation,
)
from src.ui.pages_ml import (
    page_model_training,
    page_model_comparison,
    page_prediction_playground,
    page_explainability,
    page_monitoring,
)

st.set_page_config(
    page_title="ThreatLens ML",
    page_icon="🛡",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_theme()
state.init_state()

PAGES = {
    "Overview": page_overview,
    "Dataset Explorer": page_dataset_explorer,
    "Exploratory Data Analysis": page_eda,
    "Model Training": page_model_training,
    "Model Comparison": page_model_comparison,
    "Prediction Playground": page_prediction_playground,
    "Explainability": page_explainability,
    "Model Monitoring": page_monitoring,
    "Technical Documentation": page_documentation,
}


def sidebar() -> str:
    st.sidebar.markdown("## ThreatLens ML")
    st.sidebar.caption("Explainable ML for network intrusion detection")
    st.sidebar.markdown("---")
    page = st.sidebar.radio("Navigation", list(PAGES.keys()), label_visibility="collapsed")
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Dataset status**")
    if state.has_data():
        n = len(st.session_state.df)
        st.sidebar.success(f"{n:,} rows loaded")
    else:
        st.sidebar.warning("No dataset loaded")
    st.sidebar.markdown(data_source_badge(state.data_source()), unsafe_allow_html=True)
    if state.has_models():
        st.sidebar.caption(f"Models trained: {len(st.session_state.trainer.models)}")
    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Educational project. Predictions are statistical estimates, "
        "not confirmed attacks. Human review required."
    )
    return page


def main() -> None:
    page = sidebar()
    PAGES[page]()


if __name__ == "__main__":
    main()
