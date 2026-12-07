"""Unemployment forecasting dashboard (Streamlit entry point).

Every figure on the site is read from ``dashboard_data/``, which
``scripts/build_dashboard_data.py`` rebuilds from ``Unemployment_Rates.ipynb``
(its data preparation and its saved models). ``scripts/verify_dashboard.py``
checks the site against the notebook. Pages live in ``dashboard/``.
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dashboard.common import CSS, DARK_CSS  # noqa: E402

st.set_page_config(
    page_title="Unemployment forecasting · ML vs naive",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

if "dark_mode" not in st.session_state:
    st.session_state["dark_mode"] = False


def toggle_theme() -> None:
    st.session_state["dark_mode"] = not st.session_state["dark_mode"]


st.button(
    "Toggle theme",
    icon=":material/light_mode:" if st.session_state["dark_mode"] else ":material/dark_mode:",
    key="theme_toggle",
    help="Toggle dark mode",
    on_click=toggle_theme,
    type="tertiary",
)
st.markdown(CSS + (DARK_CSS if st.session_state["dark_mode"] else ""), unsafe_allow_html=True)

pages = [
    st.Page("dashboard/overview.py", title="Overview", default=True),
    st.Page("dashboard/explore.py", title="Explore data"),
    st.Page("dashboard/models.py", title="Model results"),
    st.Page("dashboard/method.py", title="Method"),
    st.Page("dashboard/about.py", title="About"),
]
st.navigation(pages, position="top").run()
