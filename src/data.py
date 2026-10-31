"""Data loading and preparation for EduRiskDSS.

Source: UCI Student Performance dataset (Cortez & Silva, 2008).
Place student-mat.csv and student-por.csv in data/raw/.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

FILES = {"math": "student-mat.csv", "portuguese": "student-por.csv"}

# Final grade below 10 (out of 20) counts as a fail.
PASS_MARK = 10

# Feature sets for the two early-warning versions.
# G3 is the target, so it is never an input. G2 comes too late to act on.
LEAKY = ["G3", "G2"]
VERSIONS = {
    "with_G1": LEAKY,            # early warning after the first period
    "no_grades": LEAKY + ["G1"], # earliest warning, start of the year
}

EXPECTED_COLUMNS = [
    "school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
    "Mjob", "Fjob", "reason", "guardian", "traveltime", "studytime",
    "failures", "schoolsup", "famsup", "paid", "activities", "nursery",
    "higher", "internet", "romantic", "famrel", "freetime", "goout", "Dalc",
    "Walc", "health", "absences", "G1", "G2", "G3",
]


def load_course(course: str) -> pd.DataFrame:
    """Load one course file (the UCI files use ';' as separator)."""
    path = RAW / FILES[course]
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the dataset from "
            "https://archive.ics.uci.edu/dataset/320/student+performance "
            "and put both CSV files in data/raw/."
        )
    df = pd.read_csv(path, sep=";")
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    df["course"] = course
    return df


def load_all() -> pd.DataFrame:
    """Both courses stacked. Rows are course enrolments, not unique students:
    some students appear in both files."""
    return pd.concat([load_course(c) for c in FILES], ignore_index=True)


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["fail"] = (df["G3"] < PASS_MARK).astype(int)
    return df


def features_and_target(df: pd.DataFrame, version: str):
    """Return X (no leaky columns) and y for an early-warning version."""
    if "fail" not in df:
        df = add_target(df)
    drop = VERSIONS[version] + ["fail"]
    return df.drop(columns=drop), df["fail"]


def save_processed(df: pd.DataFrame, name: str = "students_with_target.csv") -> Path:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = PROCESSED / name
    df.to_csv(out, index=False)
    return out
