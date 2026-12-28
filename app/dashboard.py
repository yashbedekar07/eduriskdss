"""EduRiskDSS advisor dashboard.

Start from the project folder:  python -m streamlit run app/dashboard.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app import ui
from app.views import about, evaluation, new_students, overview, shortlist, student

st.set_page_config(page_title="EduRiskDSS", page_icon="🎓", layout="wide")
st.markdown("""<style>
.block-container {padding: 3.2rem 3rem 4rem; max-width: 1280px;}
[data-testid="stMetric"] {background: #F3F6F9; border-radius: 6px; padding: 12px 16px;}
/* Wrap long labels and values instead of cutting them off in a narrow window */
[data-testid="stMetricValue"] p, [data-testid="stMetricLabel"] p {white-space: normal !important;}
[data-testid="stMetricValue"] {font-size: 1.75rem;}
</style>""", unsafe_allow_html=True)

PAGES = {
    "shortlist": st.Page(shortlist.page, title="Shortlist", icon=":material/format_list_numbered:",
                         url_path="shortlist", default=True),
    "student": st.Page(student.page, title="Student", icon=":material/person:", url_path="student"),
    "overview": st.Page(overview.page, title="Caseload overview", icon=":material/bar_chart:",
                        url_path="overview"),
    "new": st.Page(new_students.page, title="Score new students", icon=":material/upload:",
                   url_path="new"),
    "evaluation": st.Page(evaluation.page, title="How good is the DSS?", icon=":material/fact_check:",
                          url_path="evaluation"),
    "about": st.Page(about.page, title="Rules and limits", icon=":material/info:", url_path="about"),
}
st.session_state["pages"] = PAGES

st.logo(str(ROOT / "app" / "logo.svg"), size="large")
current = st.navigation(list(PAGES.values()))
ui.sidebar()
current.run()
