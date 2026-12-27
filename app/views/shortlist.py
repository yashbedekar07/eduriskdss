"""Page 1: who should the advisor meet first?"""
import streamlit as st

from app import ui

VIEWS = {"slots": "My meetings", "risk": "All high and medium", "all": "Everyone"}


def page():
    bundle, df = ui.caseload()
    slots = min(st.session_state.slots, len(df))
    top = df.head(slots)

    st.title("Who should I meet first?")
    st.caption(f"{ui.VERSIONS[bundle.version]}. Students are ranked by their estimated risk of failing the year.")

    c = st.columns(4)
    c[0].metric("Students in this list", len(df))
    c[1].metric("High risk", int((df["level"] == "High").sum()), help="Risk of failing is 50% or more.")
    c[2].metric("Medium risk", int((df["level"] == "Medium").sum()),
                help=f"Risk between {bundle.medium_cut:.0%} and 50%. The lower limit is set so that about "
                     "85% of failing students are flagged.")
    c[3].metric(f"Likely to fail among your {slots}", f"about {top['risk'].sum():.0f}",
                help=f"Sum of the risks of your {slots} students. "
                     f"A random choice would reach about {slots * df['risk'].mean():.0f}.")

    left, right = st.columns([3, 1], vertical_alignment="bottom")
    view = left.segmented_control("Show", list(VIEWS), format_func=VIEWS.get, default="slots",
                                  key="list_view") or "slots"
    rows = {"slots": top, "risk": df[df["level"] != "Low"], "all": df}[view]
    right.download_button("Download this list", rows[["rank", "level", "risk", "main_reason", "action",
                          "also_consider", "urgency", "final_action", "status"]].to_csv().encode("utf-8-sig"),
                          "shortlist.csv", "text/csv", icon=":material/download:", width="stretch")

    if rows.empty:
        st.info("No student matches these filters.")
        return
    event = ui.student_table(rows, key=f"table_{view}", on_select="rerun", selection_mode="single-row",
                             height=min(38 + 35 * len(rows), 738))
    picked = event.selection.rows
    if picked:
        chosen = rows.index[picked[0]]
        if st.button(f"Open student {chosen}", type="primary", icon=":material/arrow_forward:"):
            st.session_state["student_id"] = chosen
            st.switch_page(st.session_state["pages"]["student"])
    else:
        st.caption("Tick the box at the left of a row to open that student.")
