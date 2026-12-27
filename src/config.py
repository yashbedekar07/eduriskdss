"""All settings and plain-language labels in one place."""

SEED = 42
N_FOLDS = 5

# "logreg" or "forest". Notebook 02 explains why logistic regression is the default.
DEFAULT_MODEL = "logreg"

# Medium risk starts at the highest cut-off that still catches this share of failing students.
TARGET_RECALL = 0.85
# High risk: the model thinks failing is more likely than passing.
HIGH_RISK = 0.50

DEFAULT_CAPACITY = 20  # "the advisor can meet 20 students"

VERSIONS = {
    "with_G1": "After first period (G1 known)",
    "no_grades": "Start of year (no grades yet)",
}
MODELS = {"logreg": "Logistic Regression", "forest": "Random Forest"}
COURSES = {"math": "Mathematics", "portuguese": "Portuguese"}
LEVELS = ["High", "Medium", "Low"]

# Columns used to recognise the same student in both course files (from the UCI merge script)
STUDENT_KEY = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
               "Mjob", "Fjob", "reason", "nursery", "internet"]

FEATURE_LABELS = {
    "school": "School", "sex": "Sex", "age": "Age", "address": "Home area",
    "famsize": "Family size", "Pstatus": "Parents living together",
    "Medu": "Mother's education", "Fedu": "Father's education",
    "Mjob": "Mother's job", "Fjob": "Father's job", "reason": "Reason for choosing school",
    "guardian": "Guardian", "traveltime": "Travel time", "studytime": "Weekly study time",
    "failures": "Past class failures", "schoolsup": "Extra school support",
    "famsup": "Family study support", "paid": "Paid extra classes",
    "activities": "Extra-curricular activities", "nursery": "Attended nursery school",
    "higher": "Wants higher education", "internet": "Internet at home",
    "romantic": "In a relationship", "famrel": "Family relationship quality",
    "freetime": "Free time", "goout": "Going out with friends",
    "Dalc": "Weekday alcohol use", "Walc": "Weekend alcohol use",
    "health": "Current health", "absences": "Absences", "G1": "First-period grade",
    "course": "Course",
}

_EDU = {0: "none", 1: "primary, 4th grade", 2: "5th to 9th grade", 3: "secondary", 4: "higher education"}
_FIVE = {i: f"{i} of 5" for i in range(1, 6)}
_YES = {"yes": "yes", "no": "no"}
VALUE_LABELS = {
    "school": {"GP": "Gabriel Pereira", "MS": "Mousinho da Silveira"},
    "sex": {"F": "female", "M": "male"},
    "address": {"U": "urban", "R": "rural"},
    "famsize": {"LE3": "3 or fewer", "GT3": "more than 3"},
    "Pstatus": {"T": "yes", "A": "no"},
    "Medu": _EDU, "Fedu": _EDU,
    "Mjob": {"at_home": "at home", "health": "health care", "services": "civil services",
             "teacher": "teacher", "other": "other"},
    "reason": {"home": "close to home", "reputation": "reputation",
               "course": "course preference", "other": "other"},
    "guardian": {"mother": "mother", "father": "father", "other": "other"},
    "traveltime": {1: "under 15 min", 2: "15 to 30 min", 3: "30 min to 1 h", 4: "over 1 h"},
    "studytime": {1: "under 2 h", 2: "2 to 5 h", 3: "5 to 10 h", 4: "over 10 h"},
    "failures": {0: "0", 1: "1", 2: "2", 3: "3 or more"},
    "course": COURSES,
    **{c: _YES for c in ["schoolsup", "famsup", "paid", "activities", "nursery",
                         "higher", "internet", "romantic"]},
    **{c: _FIVE for c in ["famrel", "freetime", "goout", "Dalc", "Walc", "health"]},
}
VALUE_LABELS["Fjob"] = VALUE_LABELS["Mjob"]

# Allowed range for plain number columns, used to check uploaded files
NUMBER_RANGES = {"age": (15, 22), "absences": (0, 93), "G1": (0, 20)}


def describe(feature: str, value) -> str:
    """Readable value, for example studytime=1 -> 'under 2 h'."""
    if feature == "G1":
        return f"{int(value)}/20"
    labels = VALUE_LABELS.get(feature, {})
    return str(labels.get(value, value))
