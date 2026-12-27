"""Page 5: honest evaluation, read from reports/tables/ (made by run_all.py)."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app import ui
from src.config import COURSES
from src.evaluate import RANKINGS, TABLES

COLORS = {"with_G1": "#257de0", "no_grades": "#f47230", "g1": "#00b894", "random": "#7d8894"}


@st.cache_data
def table(name, changed):  # `changed` makes the cache refresh after a new evaluation run
    return pd.read_csv(TABLES / f"{name}.csv")


def read(name):
    return table(name, (TABLES / f"{name}.csv").stat().st_mtime)


def page():
    st.title("How good is the DSS?")
    if not (TABLES / "calibration.csv").exists():
        st.warning("No evaluation results yet. Run this in the project folder, then reload the page:")
        st.code("python run_all.py")
        return

    slots = st.session_state.slots
    course = st.session_state.course if st.session_state.course != "both" else "math"
    st.caption("All numbers come from cross-validation: every student is scored by a model that never saw them. "
               "The school filter does not apply on this page.")
    if st.session_state.course == "both":
        st.caption("The meeting chart shows one course at a time. Now: Mathematics.")

    st.subheader(f"With {slots} meetings, how many failing students do you reach?")
    curve = read("capacity_curve").query("course == @course")
    at = curve[curve["slots"] == slots].set_index("ranking")["reached"]
    cols = st.columns(4)
    for col, (key, name) in zip(cols, RANKINGS.items()):
        col.metric(name, f"{at[name]:.1f} of {slots}")
    gap = at[RANKINGS["with_G1"]] - at[RANKINGS["g1"]]
    verdict = ("reaches about as many failing students as" if abs(gap) < 1 else
               "reaches more failing students than" if gap > 0 else "reaches fewer failing students than")
    st.info(f"{COURSES[course]}: once G1 is known, the DSS {verdict} simply sorting by G1. What it adds then is "
            f"the reason and the suggested action. At the start of the year, when no grade exists, it reaches "
            f"{at[RANKINGS['no_grades']]:.0f} instead of {at[RANKINGS['random']]:.0f} by chance.")

    fig = go.Figure()
    for key, name in RANKINGS.items():
        d = curve[curve["ranking"] == name]
        fig.add_scatter(x=d["slots"], y=d["reached"], name=name, mode="lines",
                        line=dict(color=COLORS[key], width=2, dash="dash" if key == "random" else "solid"),
                        hovertemplate="%{y:.1f}")
    fig.add_vline(x=slots, line=dict(color="#9aa5b1", width=1, dash="dot"))
    fig.update_xaxes(title="Meetings the advisor can hold", showgrid=False)
    fig.update_yaxes(title="Failing students reached", rangemode="tozero")
    ui.show(ui.style(fig, 380, hovermode="x unified", legend=dict(orientation="h", y=1.12, x=0)), key="capacity")

    st.subheader("One advisor, 100 students, 20 meetings")
    st.caption("Average of 1,000 randomly drawn caseloads")
    st.dataframe(read("caseload_simulation"), hide_index=True, width="stretch")

    st.subheader("Model comparison")
    st.caption("Cut-off tuned for 85% recall inside the training part. Mean of three repeated cross-validations.")
    st.dataframe(read("model_comparison").drop(columns=["ROC-AUC sd", "Brier"]), hide_index=True, width="stretch")
    with st.expander("Same comparison without the 53 enrolments with a final grade of 0"):
        st.dataframe(read("zero_grade_check").drop(columns=["ROC-AUC sd", "Brier"]), hide_index=True, width="stretch")

    version = ui.VERSIONS[st.session_state.version]
    a, b = st.columns([2, 3], gap="large")
    with a:
        st.subheader("Can you trust the percentages?")
        st.caption(f"{version}. Dots on the line mean the risk shown matches what really happened.")
        d = read("calibration").query("Version == @version")
        fig = go.Figure()
        fig.add_scatter(x=[0, 100], y=[0, 100], mode="lines", line=dict(color="#9aa5b1", dash="dot", width=1),
                        hoverinfo="skip")
        fig.add_scatter(x=d["predicted"], y=d["observed"], mode="lines+markers", customdata=d["n"],
                        line=dict(color=ui.ACCENT, width=2), marker=dict(size=9),
                        hovertemplate="Predicted %{x:.0f}%, really failed %{y:.0f}%"
                                      "<br>%{customdata} enrolments<extra></extra>")
        fig.update_xaxes(title="Average predicted risk", ticksuffix="%", range=[0, 100])
        fig.update_yaxes(title="Really failed", ticksuffix="%", range=[0, 100])
        ui.show(ui.style(fig, 340, showlegend=False), key="calibration")
    with b:
        st.subheader("Is it fair to different groups?")
        st.caption(f"{version}. Recall = share of failing students who are flagged.")
        d = read("fairness").query("Version == @version").drop(columns=["Version", "Enrolments"])
        st.dataframe(d, hide_index=True, width="stretch", height=318)
