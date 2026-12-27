"""Page 6: decision rules and limits, so the advisor knows what is behind a suggestion."""
import streamlit as st

from app import ui
from src.config import HIGH_RISK, TARGET_RECALL
from src.rules import ACTION_TEXT, URGENCY, rules_table


def page():
    bundle = ui.get_bundle(st.session_state.version)
    st.title("Rules and limits")

    st.subheader("From risk to risk level")
    st.table({"Level": [ui.LEVEL_ICON[k] for k in URGENCY],
              "Risk of failing": [f"{HIGH_RISK:.0%} or more", f"{bundle.medium_cut:.0%} to {HIGH_RISK:.0%}",
                                  f"below {bundle.medium_cut:.0%}"],
              "When": list(URGENCY.values())})
    st.caption(f"The medium limit is tuned to flag about {TARGET_RECALL:.0%} of failing students, "
               "because missing one is worse than a false alarm.")

    st.subheader("From main reason to action")
    st.write("A rule counts only if its condition is true and the model says this answer raises the student's "
             "risk. The rule with the strongest effect gives the action. If no rule fits, the DSS suggests an "
             "advisor check-in.")
    st.dataframe(rules_table(), hide_index=True, width="stretch", height=388)
    with st.expander("What each action means"):
        for name, text in ACTION_TEXT.items():
            st.markdown(f"- **{name}:** {text}")

    st.subheader("Limits")
    st.markdown("""
- **Small and old data.** 1,044 course enrolments from two Portuguese schools. The DSS must be tested again before
  any other school uses it.
- **Absences have no dates.** The dataset gives one total per student, which may include absences from late in the
  year. The early-warning results may therefore be too optimistic.
- **53 enrolments have a final grade of 0 and no absences.** The data does not say why. They are kept as fails.
- **Patterns, not causes.** For example, students with extra school support have a higher risk probably because
  support is offered to students who already struggle.
- **Labels can hurt.** A risk level is a reason to offer help, never a judgement. Do not show it to classmates and
  do not use it for grading.
""")
