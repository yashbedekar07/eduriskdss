"""Decision model: from risk level and main risk reason to a recommended intervention.

A rule counts for a student only when BOTH are true:
  1. its condition holds (for example more than 10 absences), and
  2. SHAP says this feature raises the risk of this student noticeably.
The matching rule with the largest SHAP contribution is the main reason. The strongest rule
that leads to a different intervention is offered as "also consider".
"""
from dataclasses import dataclass
from typing import Callable

import pandas as pd

from .config import FEATURE_LABELS, describe

TUTORING = "Tutoring"
COUNSELLING = "Counselling"
ATTENDANCE = "Attendance follow-up"
CHECK_IN = "Advisor check-in"
NO_ACTION = "No action now"
INTERVENTIONS = [TUTORING, COUNSELLING, ATTENDANCE, CHECK_IN, NO_ACTION]

ACTION_TEXT = {
    TUTORING: "Offer subject tutoring and agree a weekly study plan.",
    COUNSELLING: "Invite the student to a confidential talk about goals and wellbeing.",
    ATTENDANCE: "Ask about the reasons for the absences and agree an attendance goal.",
    CHECK_IN: "Have a short open talk. The risk is raised, but no single rule explains why.",
    NO_ACTION: "Keep monitoring. Check again when the next grades arrive.",
}
URGENCY = {"High": "This week", "Medium": "Within 2 weeks", "Low": "Monitor"}

# A feature must carry at least this share of all SHAP contributions to count as a reason
MIN_SHARE = 0.03


@dataclass(frozen=True)
class Rule:
    code: str
    feature: str
    condition: str
    test: Callable
    intervention: str
    private: bool = False  # sensitive: hidden behind a neutral label in the shared list


RULES = [
    Rule("R1", "absences", "more than 10 absences", lambda v: v > 10, ATTENDANCE),
    Rule("R2", "G1", "first-period grade below 10", lambda v: v < 10, TUTORING),
    Rule("R3", "failures", "at least 1 past class failure", lambda v: v >= 1, TUTORING),
    Rule("R4", "studytime", "studies under 2 hours a week", lambda v: v == 1, TUTORING),
    Rule("R5", "higher", "does not plan higher education", lambda v: v == "no", COUNSELLING),
    Rule("R6", "goout", "goes out often (4 or 5 of 5)", lambda v: v >= 4, COUNSELLING),
    Rule("R7", "Dalc", "weekday alcohol use 3 of 5 or more", lambda v: v >= 3, COUNSELLING, True),
    Rule("R8", "Walc", "weekend alcohol use 4 of 5 or more", lambda v: v >= 4, COUNSELLING, True),
    Rule("R9", "famrel", "family relationship 1 or 2 of 5", lambda v: v <= 2, COUNSELLING, True),
    Rule("R10", "health", "current health 1 or 2 of 5", lambda v: v <= 2, COUNSELLING, True),
]
PRIVATE_LABEL = "Personal circumstances"


def rules_table() -> pd.DataFrame:
    return pd.DataFrame([{"Rule": r.code, "If": r.condition, "Then recommend": r.intervention,
                          "Shown in list as": PRIVATE_LABEL if r.private else FEATURE_LABELS[r.feature]}
                         for r in RULES])


def matching_rules(student: pd.Series, shap_row: pd.Series) -> list:
    """Rules that apply to this student, strongest SHAP contribution first."""
    total = shap_row.abs().sum()
    hits = [(shap_row[r.feature], r) for r in RULES
            if r.feature in shap_row.index and r.test(student[r.feature])
            and shap_row[r.feature] > 0 and shap_row[r.feature] >= MIN_SHARE * total]
    return [r for _, r in sorted(hits, key=lambda h: -h[0])]


def reason_text(rule: Rule, student: pd.Series, shared: bool = True) -> str:
    if shared and rule.private:
        return PRIVATE_LABEL
    return f"{FEATURE_LABELS[rule.feature]}: {describe(rule.feature, student[rule.feature])}"


def recommend(level: str, student: pd.Series, shap_row: pd.Series) -> dict:
    """Recommended action, reason and optional second action for one student."""
    out = {"urgency": URGENCY[level], "also_consider": "", "rule": ""}
    if level == "Low":
        return {**out, "main_reason": "", "action": NO_ACTION}
    hits = matching_rules(student, shap_row)
    if not hits:
        return {**out, "main_reason": "No single clear reason", "action": CHECK_IN}
    main = hits[0]
    second = next((r.intervention for r in hits if r.intervention != main.intervention), "")
    return {**out, "main_reason": reason_text(main, student), "action": main.intervention,
            "also_consider": second, "rule": main.code}
