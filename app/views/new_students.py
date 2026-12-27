"""Page 4: score students who are not in the dataset, from a CSV file or a form."""
import pandas as pd
import streamlit as st

from app import ui
from src.config import FEATURE_LABELS, NUMBER_RANGES, VALUE_LABELS, describe
from src.pipeline import score_new
from src.rules import ACTION_TEXT

MAIN = ["course", "G1", "absences", "failures", "studytime", "higher", "goout", "schoolsup", "famsup"]


def check(data: pd.DataFrame, needed: list) -> list:
    """Readable list of problems in an uploaded table."""
    missing = [c for c in needed if c not in data.columns]
    if missing:
        return [f"Missing columns: {', '.join(missing)}"]
    problems = []
    for column in needed:
        if column in NUMBER_RANGES:
            low, high = NUMBER_RANGES[column]
            bad = ~pd.to_numeric(data[column], errors="coerce").between(low, high)
            allowed = f"a number from {low} to {high}"
        else:
            bad = ~data[column].isin(VALUE_LABELS[column])
            allowed = "one of " + ", ".join(map(str, VALUE_LABELS[column]))
        if bad.any():
            lines = ", ".join(str(i + 2) for i in data.index[bad][:5])
            problems.append(f"{column}: line {lines} must be {allowed}")
    return problems


def page():
    bundle = ui.get_bundle(st.session_state.version)
    needed = list(bundle.background.columns)
    st.title("Score new students")
    st.caption(f"{ui.VERSIONS[bundle.version]}. Nothing you enter here is saved.")
    upload, single = st.tabs(["Upload a class list", "Enter one student"])
    with upload:
        upload_tab(bundle, needed)
    with single:
        form_tab(bundle, needed)


def upload_tab(bundle, needed):
    example = bundle.background.sample(5, random_state=1).reset_index(drop=True)
    example.insert(0, "student_id", [f"N-{i:03d}" for i in range(1, 6)])
    st.write("Use the same columns as the UCI dataset. An optional `student_id` column is kept.")
    st.download_button("Download example file", example.to_csv(index=False).encode("utf-8-sig"),
                       f"example_{bundle.version}.csv", "text/csv", icon=":material/download:")
    file = st.file_uploader("CSV file", type="csv")
    if file is None:
        return
    try:
        data = pd.read_csv(file, sep=None, engine="python", encoding="utf-8-sig")
    except Exception as error:
        st.error(f"This file could not be read as CSV: {error}")
        return
    problems = check(data, needed) if len(data) else ["The file has no rows"]
    if problems:
        st.error("Please fix the file and upload it again:\n\n" + "\n".join(f"- {p}" for p in problems))
        return
    ids = data["student_id"] if "student_id" in data else pd.Series(range(1, len(data) + 1))
    data = data.set_index(ids.astype(str).rename("student_id"))
    result, _ = score_new(bundle, data)
    result = result.sort_values("risk", ascending=False)
    result = result.assign(rank=range(1, len(result) + 1))
    columns = ["rank", "level", "risk", "main_reason", "action", "also_consider", "urgency"]
    ui.student_table(result, key="new_table", columns=columns)
    st.download_button("Download result", result[columns].to_csv().encode("utf-8-sig"),
                       "scored_students.csv", "text/csv", icon=":material/download:")


def field(column, default):
    if column in NUMBER_RANGES:
        low, high = NUMBER_RANGES[column]
        return st.number_input(FEATURE_LABELS[column], low, high, int(default), key=f"new_{column}")
    options = list(VALUE_LABELS[column])
    return st.selectbox(FEATURE_LABELS[column], options, index=options.index(default), key=f"new_{column}",
                        format_func=lambda v: describe(column, v))


def form_tab(bundle, needed):
    typical = bundle.background.mode().iloc[0]
    for column in NUMBER_RANGES:
        if column in needed:
            typical[column] = int(bundle.background[column].median())
    if st.session_state.course != "both":
        typical["course"] = st.session_state.course
    answers = {}
    with st.form("new_student"):
        cols = st.columns(3)
        for i, column in enumerate([c for c in MAIN if c in needed]):
            with cols[i % 3]:
                answers[column] = field(column, typical[column])
        with st.expander("More details (filled with the most common answer)"):
            cols = st.columns(3)
            for i, column in enumerate([c for c in needed if c not in MAIN]):
                with cols[i % 3]:
                    answers[column] = field(column, typical[column])
        sent = st.form_submit_button("Calculate risk", type="primary")
    if not sent:
        return
    X = pd.DataFrame([answers])[needed]
    result, shap_table = score_new(bundle, X)
    row = result.iloc[0]
    left, right = st.columns([2, 3], gap="large")
    with left:
        st.metric("Risk of failing", f"{row['risk']:.0%}", help="Estimated from past students.")
        st.metric("Risk level", ui.LEVEL_ICON[row["level"]])
        with st.container(border=True):
            st.markdown(f"**{row['action']}** · {row['urgency']}")
            st.write(ACTION_TEXT[row["action"]])
            if row["main_reason"]:
                st.caption(f"Main reason: {row['main_reason']}")
            if row["also_consider"]:
                st.write(f"Also consider: {row['also_consider']}")
    with right:
        ui.show(ui.reasons_chart(row, shap_table.iloc[0], reveal=False), key="new_reasons")
