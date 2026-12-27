"""Page 3: the whole caseload at a glance."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from app import ui
from src.config import LEVELS


def page():
    bundle, df = ui.caseload()
    st.title("Caseload overview")
    if df.empty:
        st.info("No student matches these filters.")
        return
    flagged = df[df["level"] != "Low"]
    st.caption(f"{ui.VERSIONS[bundle.version]}. {len(df)} students, {len(flagged)} at high or medium risk.")

    st.subheader("How is the risk spread?")
    st.caption("Number of students in each 5-point risk band")
    edges = np.arange(0, 1.0001, 0.05)
    fig = go.Figure()
    for level in reversed(LEVELS):
        counts, _ = np.histogram(df.loc[df["level"] == level, "risk"], edges)
        fig.add_bar(x=(edges[:-1] + 0.025) * 100, y=counts, name=ui.LEVEL_ICON[level],
                    marker=dict(color=ui.LEVEL_COLOR[level], line=dict(color="#fff", width=1)), width=4.6,
                    customdata=np.c_[edges[:-1] * 100, edges[1:] * 100],
                    hovertemplate="Risk %{customdata[0]:.0f}% to %{customdata[1]:.0f}%: "
                                  "%{y} students<extra>" + level + "</extra>")
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title="Risk of failing", ticksuffix="%", showgrid=False, range=[0, 100])
    fig.update_yaxes(title="Students")
    ui.show(ui.style(fig, 300, legend=dict(orientation="h", y=1.15, x=0)), key="spread")

    if flagged.empty:
        st.info("Nobody in this list is at high or medium risk.")
        return
    a, b = st.columns(2, gap="large")
    with a:
        st.subheader("Main reasons")
        st.caption("Students at high or medium risk")
        ui.show(ui.count_chart(flagged["main_reason"].str.split(":").str[0].value_counts()), key="reasons")
    with b:
        st.subheader("Support you would need")
        st.caption("Recommended first action for the same students")
        ui.show(ui.count_chart(flagged["action"].value_counts()), key="actions")
    also = flagged["also_consider"].value_counts().drop("", errors="ignore")
    if len(also):
        st.markdown("**Second support to consider:** " + ", ".join(f"{k} ({v})" for k, v in also.items()))
