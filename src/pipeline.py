"""Build everything the dashboard needs: scored students, explanations and final models."""
import json
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
import sklearn

from .config import DEFAULT_MODEL, SEED, VERSIONS
from .data import PROCESSED, ROOT, add_target, features_and_target, load_all
from .explain import shap_by_feature
from .model import folds, make_model, recall_threshold, risk_level, student_groups
from .rules import recommend

MODEL_DIR = ROOT / "models"


@dataclass
class Bundle:
    """One early-warning version, ready to use."""
    version: str
    students: pd.DataFrame   # one row per enrolment, with risk, level and recommendation
    shap: pd.DataFrame       # same index, one column per input feature
    medium_cut: float
    model: object            # trained on all rows, for new students only
    background: pd.DataFrame


def load_students() -> pd.DataFrame:
    """Prepared data with an anonymous id: M-001 for mathematics, P-001 for Portuguese."""
    df = add_target(load_all())
    number = df.groupby("course").cumcount() + 1
    ids = df["course"].str[0].str.upper() + "-" + number.astype(str).str.zfill(3)
    return df.set_index(ids.rename("student_id"))


def add_recommendations(students, shap_table, medium_cut):
    levels = risk_level(students["risk"], medium_cut)
    rows = [recommend(level, students.iloc[i], shap_table.iloc[i]) for i, level in enumerate(levels)]
    return students.assign(level=levels).join(pd.DataFrame(rows, index=students.index))


def build(version: str, model_name: str = DEFAULT_MODEL) -> Bundle:
    df = load_students()
    X, y = features_and_target(df, version)
    risk, parts = np.zeros(len(df)), []
    # Risk AND explanation come from a model that did not see the student in training
    for train, test in folds(X, y, student_groups(df), SEED):
        fold_model = make_model(model_name, X).fit(X.iloc[train], y.iloc[train])
        risk[test] = fold_model.predict_proba(X.iloc[test])[:, 1]
        parts.append(shap_by_feature(fold_model, X.iloc[train], X.iloc[test])[0])
    shap_table = pd.concat(parts).loc[df.index]
    cut = recall_threshold(y, risk)
    students = add_recommendations(df.assign(risk=risk), shap_table, cut)
    return Bundle(version, students, shap_table, cut, make_model(model_name, X).fit(X, y), X)


def score_new(bundle: Bundle, X: pd.DataFrame):
    """Score students who are not in the dataset. Returns (students, contributions)."""
    X = X[bundle.background.columns]
    shap_table, _ = shap_by_feature(bundle.model, bundle.background, X)
    risk = bundle.model.predict_proba(X)[:, 1]
    return add_recommendations(X.assign(risk=risk), shap_table, bundle.medium_cut), shap_table


def _stamp(model_name):
    return {"model": model_name, "sklearn": sklearn.__version__, "pandas": pd.__version__}


def save(bundle: Bundle, model_name: str = DEFAULT_MODEL) -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_DIR / f"{bundle.version}.joblib")
    (MODEL_DIR / f"{bundle.version}.json").write_text(json.dumps(_stamp(model_name)))
    bundle.students.to_csv(PROCESSED / f"scored_{bundle.version}.csv")


def load_or_build(version: str) -> Bundle:
    """Use the saved result, or rebuild it when it is missing or from other library versions."""
    stamp = MODEL_DIR / f"{version}.json"
    if stamp.exists() and json.loads(stamp.read_text()) == _stamp(DEFAULT_MODEL):
        return joblib.load(MODEL_DIR / f"{version}.joblib")
    bundle = build(version)
    save(bundle)
    return bundle


def build_all() -> dict:
    bundles = {v: build(v) for v in VERSIONS}
    for bundle in bundles.values():
        save(bundle)
    return bundles
