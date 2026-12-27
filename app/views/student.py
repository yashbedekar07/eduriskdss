"""Page 2: one student. Why is the risk raised, what is suggested, what does the advisor decide?"""
import pandas as pd
import streamlit as st

from app import ui
from src.config import FEATURE_LABELS, describe
from src.rules import ACTION_TEXT, INTERVENTIONS, matching_rules, reason_text

FACTS = ["course", "school", "age", "absences", "failures", "studytime", "schoolsup", "famsup", "paid",
         "higher", "goout", "traveltime"]


def page():
    bundle, df = ui.caseload()
    if df.empty:
        st.info("No student matches these filters.")
        return
    ids = list(df.index)
    if st.session_state.get("student_id") not in ids:
        st.session_state["student_id"] = ids[0]
    st.session_state["student_id"] = st.session_state["student_id"]  # keep it when the page changes

    st.title("One student in detail")
    chosen = st.selectbox("Student", ids, key="student_id",
                          format_func=lambda i: f"{i}  ·  rank {df.at[i, 'rank']}  ·  {df.at[i, 'level']} risk")
    row, shap_row = df.loc[chosen], bundle.shap.loc[chosen]

    c = st.columns(3)
    c[0].metric("Risk of failing", f"{row['risk']:.0%}")
    c[1].metric("Risk level", ui.LEVEL_ICON[row["level"]])
    c[2].metric("Rank in your list", f"{row['rank']} of {len(df)}")

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Why this risk?")
        reveal = st.toggle("Show sensitive details", key="reveal",
                           help="Health, alcohol use, family and relationship answers.")
        ui.show(ui.reasons_chart(row, shap_row, reveal), key="reasons")
        st.caption("These are patterns in past data, not proven causes. Talk to the student before drawing "
                   "conclusions.")
    with right:
        st.subheader("Recommended action")
        with st.container(border=True):
            st.markdown(f"**{row['action']}** · {row['urgency']}")
            st.write(ACTION_TEXT[row["action"]])
            if row["main_reason"]:
                st.caption(f"Main reason: {row['main_reason']}")
            if row["also_consider"]:
                st.markdown(f"**Also consider: {row['also_consider']}**")
                st.write(ACTION_TEXT[row["also_consider"]])
        rules = matching_rules(row, shap_row)
        if rules and row["level"] != "Low":
            with st.expander("Rules that matched"):
                for r in rules:
                    st.markdown(f"- {r.code}: {reason_text(r, row, shared=not reveal)} → {r.intervention}")
        decision_form(chosen, row, bundle.version)

    st.subheader("Facts")
    facts = FACTS + (["G1"] if bundle.version == "with_G1" else [])
    if reveal:
        facts = facts + ui.PRIVATE_FEATURES
    table = pd.DataFrame({"Item": [FEATURE_LABELS[f] for f in facts],
                          "Answer": [describe(f, row[f]) for f in facts]})
    half = (len(table) + 1) // 2
    a, b = st.columns(2)
    a.dataframe(table[:half], hide_index=True, width="stretch")
    b.dataframe(table[half:], hide_index=True, width="stretch")

    with st.expander("What really happened (only known because this is past data)"):
        st.write(f"Final grade {row['G3']}/20: {'failed' if row['fail'] else 'passed'}. "
                 "The model that scored this student was trained without this student.")


def decision_form(student_id, row, version):
    st.subheader("Your decision")
    history = ui.read_log().query("student_id == @student_id")
    last = history.iloc[-1] if len(history) else {}
    with st.form(f"decision_{student_id}_{version}"):
        action = st.selectbox("Action", INTERVENTIONS, index=INTERVENTIONS.index(row["final_action"]),
                              help="Starts with the DSS recommendation. Change it if you know better.")
        status = st.selectbox("Status", ui.STATUSES,
                              index=ui.STATUSES.index(last["status"]) if len(history) else 0)
        note = st.text_input("Note (optional)", max_chars=300,
                             placeholder="For example: already has a tutor")
        if st.form_submit_button("Save decision", type="primary"):
            ui.write_log(student_id=student_id, stage=version, dss_action=row["action"],
                         advisor_action=action, status=status, note=note)
            st.session_state["saved"] = f"Saved for {student_id}: {action}, {status.lower()}."
            st.rerun()
    if "saved" in st.session_state:
        st.success(st.session_state.pop("saved"))
    if len(history):
        with st.expander(f"History ({len(history)})"):
            st.dataframe(history.drop(columns="student_id")[::-1], hide_index=True, width="stretch")
