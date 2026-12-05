"""Unemployment forecasting dashboard (Hugging Face Space entry point).

Every figure on the site is read from ``dashboard_data/``, which
``scripts/build_dashboard_data.py`` rebuilds from ``Unemployment_Rates.ipynb``
(its data preparation and its saved models). ``scripts/verify_dashboard.py``
checks the site against the notebook. Pages live in ``dashboard/``.
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dashboard.common import CSS  # noqa: E402

st.set_page_config(
    page_title="Unemployment forecasting · ML vs naive",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(CSS, unsafe_allow_html=True)

pages = [
    st.Page("dashboard/overview.py", title="Overview", icon=":material/home:", default=True),
    st.Page("dashboard/explore.py", title="Explore data", icon=":material/public:"),
    st.Page("dashboard/models.py", title="Model results", icon=":material/leaderboard:"),
    st.Page("dashboard/method.py", title="Method", icon=":material/account_tree:"),
    st.Page("dashboard/about.py", title="About", icon=":material/info:"),
]
st.navigation(pages, position="top").run()
