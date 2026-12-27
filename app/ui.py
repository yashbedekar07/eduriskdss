"""Shared parts of the dashboard: data access, filters, colours, charts and the advisor log."""
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import COURSES, DEFAULT_CAPACITY, VERSIONS, VALUE_LABELS, FEATURE_LABELS, describe
from src.data import PROCESSED
from src.pipeline import Bundle, load_or_build
from src.rules import PRIVATE_LABEL

ACCENT = "#1F4E79"
LEVEL_COLOR = {"High": "#dc3c3d", "Medium": "#fbb315", "Low": "#9aa5b1"}
LEVEL_ICON = {"High": "▲ High", "Medium": "◆ Medium", "Low": "● Low"}  # never colour alone
RAISES, LOWERS = "#dc3c3d", "#257de0"
PRIVATE_FEATURES = ["Dalc", "Walc", "famrel", "health", "romantic", "Pstatus"]

LOG_FILE = PROCESSED / "advisor_log.csv"
LOG_COLUMNS = ["time", "student_id", "stage", "dss_action", "advisor_action", "status", "note"]
STATUSES = ["Planned", "Contacted", "Done", "Not needed"]


@st.cache_resource(show_spinner="Training the model for the first time. This takes a few seconds.")
def get_bundle(version: str) -> Bundle:
    return load_or_build(version)


def sidebar() -> None:
    """Filters shared by all pages. Values are kept when the page changes."""
    defaults = {"version": "with_G1", "course": "math", "school": "All", "slots": DEFAULT_CAPACITY}
    for key, value in defaults.items():
        st.session_state[key] = st.session_state.get(key, value)
    with st.sidebar:
        st.markdown("### Your caseload")
        st.radio("Point in the school year", list(VERSIONS), format_func=VERSIONS.get, key="version",
                 help="Before the first grades exist, the warning is earlier but less accurate.")
        st.selectbox("Course", [*COURSES, "both"], key="course",
                     format_func=lambda c: COURSES.get(c, "Both courses (enrolments)"))
        st.selectbox("School", ["All", *VALUE_LABELS["school"]], key="school",
                     format_func=lambda s: VALUE_LABELS["school"].get(s, "Both schools"))
        st.slider("Meetings you can hold this term", 5, 60, key="slots")
        st.divider()
        st.caption("The DSS suggests. You decide. Every recommendation can be changed on the student page.")


def caseload():
    """Students that match the filters, highest risk first, with rank and log status."""
    bundle = get_bundle(st.session_state.version)
    df = bundle.students
    if st.session_state.course != "both":
        df = df[df["course"] == st.session_state.course]
    if st.session_state.school != "All":
        df = df[df["school"] == st.session_state.school]
    df = df.sort_values("risk", ascending=False)
    df = df.assign(rank=range(1, len(df) + 1))
    latest = read_log().drop_duplicates("student_id", keep="last").set_index("student_id")
    status = latest["status"].reindex(df.index).fillna("Open")
    chosen = latest["advisor_action"].reindex(df.index)
    return bundle, df.assign(status=status, final_action=chosen.fillna(df["action"]))


# ---------- advisor log ----------
def read_log() -> pd.DataFrame:
    if LOG_FILE.exists():
        return pd.read_csv(LOG_FILE, dtype=str, keep_default_na=False)
    return pd.DataFrame(columns=LOG_COLUMNS)


def write_log(**entry) -> None:
    entry["time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame([entry])[LOG_COLUMNS]
    row.to_csv(LOG_FILE, mode="a", header=not LOG_FILE.exists(), index=False)


# ---------- display helpers ----------
def color_level(value: str) -> str:
    for level, icon in LEVEL_ICON.items():
        if value == icon:
            background = {"High": "#fbe3e3", "Medium": "#fef1d3", "Low": "#eef1f4"}[level]
            return f"background-color: {background}; color: #1B2733; font-weight: 600"
    return ""


def student_table(df: pd.DataFrame, key: str, columns=None, **kwargs):
    """Ranked table used on the shortlist and for new students."""
    columns = columns or ["rank", "level", "risk", "main_reason", "final_action",
                          "also_consider", "urgency", "status"]
    show = df[columns].assign(level=df["level"].map(LEVEL_ICON), risk=df["risk"] * 100)
    config = {
        "student_id": st.column_config.TextColumn("Student", width=60),
        "rank": st.column_config.NumberColumn("Rank", width=45),
        "level": st.column_config.TextColumn("Risk level", width=84),
        "risk": st.column_config.ProgressColumn("Risk of failing", format="%.0f%%", width=130,
                                                min_value=0, max_value=100),
        "main_reason": st.column_config.TextColumn("Main reason", width=190),
        "action": st.column_config.TextColumn("Recommended action", width=150),
        "final_action": st.column_config.TextColumn(
            "Action", width=145, help="The DSS recommendation, or your own choice if you changed it."),
        "also_consider": st.column_config.TextColumn("Also consider", width=145),
        "urgency": st.column_config.TextColumn("When", width=100),
        "status": st.column_config.TextColumn("Status", width=70),
    }
    return st.dataframe(show.style.map(color_level, subset=["level"]), width="stretch",
                        column_config=config, key=key, **kwargs)


def style(fig: go.Figure, height=320, **layout) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=8, b=8), bargap=0.35,
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(size=13, color="#1B2733"), **layout)
    fig.update_xaxes(gridcolor="#E6EBF0", zerolinecolor="#C5CED8", automargin=True)
    fig.update_yaxes(gridcolor="#E6EBF0", zerolinecolor="#C5CED8", automargin=True)
    return fig


def show(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})


def reasons_chart(student: pd.Series, shap_row: pd.Series, reveal: bool, top=8) -> go.Figure:
    """What pushes this student's risk up or down, strongest first."""
    parts = shap_row.copy()
    label = {f: f"{FEATURE_LABELS[f]}: {describe(f, student[f])}" for f in parts.index}
    if not reveal:
        hidden = [f for f in PRIVATE_FEATURES if f in parts.index]
        parts[PRIVATE_LABEL] = parts[hidden].sum()
        parts = parts.drop(hidden)
        label[PRIVATE_LABEL] = f"{PRIVATE_LABEL} (hidden)"
    parts = parts.loc[parts.abs().sort_values(ascending=False).index[:top]][::-1]
    fig = go.Figure()
    for name, mask, color in [("Raises the risk", parts > 0, RAISES), ("Lowers the risk", parts <= 0, LOWERS)]:
        fig.add_bar(x=parts[mask], y=[label[f] for f in parts[mask].index], orientation="h", name=name,
                    marker=dict(color=color, cornerradius=4), text=[f"{v:+.2f}" for v in parts[mask]],
                    textposition="outside", cliponaxis=False,
                    hovertemplate="%{y}<br>" + name + ": %{x:+.2f}<extra></extra>")
    low, high = min(parts.min(), 0), max(parts.max(), 0)
    pad = 0.2 * (high - low)  # room for the numbers beside the bars
    fig.update_yaxes(categoryorder="array", categoryarray=[label[f] for f in parts.index], showgrid=False)
    fig.update_xaxes(range=[low - (pad if low < 0 else 0), high + pad],
                     title="Contribution compared with an average student")
    return style(fig, height=370, legend=dict(orientation="h", y=1.12, x=0, traceorder="normal"))


def count_chart(counts: pd.Series, unit="students") -> go.Figure:
    counts = counts[counts > 0].sort_values()
    fig = go.Figure(go.Bar(x=counts.values, y=counts.index, orientation="h", text=counts.values,
                           textposition="outside", cliponaxis=False,
                           marker=dict(color=ACCENT, cornerradius=4),
                           hovertemplate="%{y}: %{x} " + unit + "<extra></extra>"))
    fig.update_xaxes(visible=False, range=[0, max(counts.max(), 1) * 1.15])
    fig.update_yaxes(showgrid=False)
    return style(fig, height=max(120, 42 * len(counts) + 20))
