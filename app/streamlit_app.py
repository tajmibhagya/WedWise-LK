"""WedWise LK: Sri Lankan wedding planning website.

Run with:  streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import streamlit as st

APP = Path(__file__).resolve().parent
sys.path[:0] = [str(APP), str(APP.parent / "src")]

import ui  # noqa: E402

st.set_page_config(page_title="WedWise LK", page_icon="💍", layout="wide")
# Re-saving the value keeps the switch on when a button moves to another page.
st.session_state.dark_mode = st.session_state.get("dark_mode", False)
# One style block, so the dark rules cannot be dropped when the page changes.
st.html(ui.CSS + ui.background_css() + (ui.DARK_CSS if st.session_state.get("dark_mode") else ""))
ui.init_state()

page = st.navigation([
    st.Page("views/home.py", title="Home", default=True),
    st.Page("views/plan.py", title="Plan Your Wedding", url_path="plan"),
    st.Page("views/budget.py", title="Estimated Budget", url_path="budget"),
    st.Page("views/dashboard.py", title="Dashboard", url_path="dashboard"),
    st.Page("views/about.py", title="About Us", url_path="about"),
], position="top")

with st.container(horizontal=True, horizontal_alignment="right"):
    st.toggle(":material/dark_mode: Dark mode", key="dark_mode")
page.run()

st.divider()
st.caption("WedWise LK · Bridal outfit and make-up figures are evaluated estimates from a pricing rule, not shop quotes. Hotel prices were collected from public web pages and are not yet confirmed "
           "by the vendors. Ask each vendor for a quote before you decide.")
