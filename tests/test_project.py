"""Checks for data, model, rules and dashboard. Run in the project folder:  python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import ui
from app.views.new_students import check
from src import pipeline
from src.config import LEVELS, VERSIONS
from src.data import add_target, features_and_target, load_all
from src.evaluate import expected_hits
from src.explain import shap_by_feature
from src.model import folds, make_model, risk_level, student_groups
from src.rules import INTERVENTIONS, PRIVATE_LABEL, recommend


@pytest.fixture(scope="module", params=list(VERSIONS))
def bundle(request):
    return pipeline.load_or_build(request.param)


def test_data_matches_notebook_01():
    df = add_target(load_all())
    assert df.shape == (1044, 35)
    assert df.groupby("course")["fail"].sum().to_dict() == {"math": 130, "portuguese": 100}


@pytest.mark.parametrize("version,n", [("with_G1", 32), ("no_grades", 31)])
def test_no_leaky_columns(version, n):
    X, _ = features_and_target(add_target(load_all()), version)
    assert X.shape[1] == n
    assert not {"G2", "G3", "fail"} & set(X.columns)


def test_same_student_never_in_train_and_test():
    df = add_target(load_all())
    groups = student_groups(df)
    for train, test in folds(df, df["fail"], groups):
        assert not set(groups[train]) & set(groups[test])


@pytest.mark.parametrize("name", ["logreg", "forest"])
def test_shap_adds_up_to_the_model_output(name):
    X, y = features_and_target(add_target(load_all()), "with_G1")
    model = make_model(name, X).fit(X, y)
    values, base = shap_by_feature(model, X, X.head(20))
    risk = model.predict_proba(X.head(20))[:, 1]
    target = np.log(risk / (1 - risk)) if name == "logreg" else risk
    np.testing.assert_allclose(base + values.sum(axis=1), target, atol=1e-6)


def test_recommendations_are_complete(bundle):
    s = bundle.students
    assert s["risk"].between(0, 1).all()
    assert set(s["level"]) <= set(LEVELS) and set(s["action"]) <= set(INTERVENTIONS)
    assert (s.loc[s["level"] == "Low", "action"] == "No action now").all()
    assert (s.loc[s["level"] != "Low", "action"] != "No action now").all()
    assert s.loc[s["level"] != "Low", "fail"].sum() >= 0.85 * s["fail"].sum()


def test_rule_needs_condition_and_positive_effect():
    student = pd.Series({"absences": 20, "failures": 1, "Dalc": 5})
    effect = lambda a, f, d: pd.Series({"absences": a, "failures": f, "Dalc": d})
    assert recommend("High", student, effect(2, 1, 0))["action"] == "Attendance follow-up"
    assert recommend("High", student, effect(2, 1, 0))["also_consider"] == "Tutoring"
    assert recommend("High", student, effect(-2, 1, 0))["action"] == "Tutoring"
    assert recommend("High", student, effect(0, 0, 1))["main_reason"] == PRIVATE_LABEL
    assert recommend("High", student, effect(-1, -1, -1))["action"] == "Advisor check-in"
    assert recommend("Low", student, effect(2, 1, 0))["action"] == "No action now"


def test_risk_levels():
    assert list(risk_level([0.9, 0.5, 0.3, 0.1], 0.25)) == ["High", "High", "Medium", "Low"]


def test_expected_hits_shares_ties():
    assert expected_hits([1, 0, 1, 0], [3, 2, 2, 1], 2) == 1.5


def test_upload_check(bundle):
    needed = list(bundle.background.columns)
    good = bundle.background.head(3).reset_index(drop=True)
    assert check(good, needed) == []
    assert "Missing columns" in check(good.drop(columns="absences"), needed)[0]
    assert "line 2" in check(good.assign(age=[99, 16, 16]), needed)[0]
    assert "sex" in check(good.assign(sex=["x", "F", "F"]), needed)[0]


# ---------- dashboard ----------
@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(ui, "LOG_FILE", tmp_path / "log.csv")
    return AppTest.from_file(str(ROOT / "app" / "dashboard.py"), default_timeout=120).run()


VIEW_CODE = """
import streamlit as st
from app import ui
from app.views import {name}
ui.sidebar()
{name}.page()
"""


@pytest.mark.parametrize("name", ["shortlist", "student", "overview", "new_students", "evaluation", "about"])
@pytest.mark.parametrize("version", list(VERSIONS))
def test_every_page_runs(name, version, tmp_path, monkeypatch):
    monkeypatch.setattr(ui, "LOG_FILE", tmp_path / "log.csv")
    at = AppTest.from_string(VIEW_CODE.format(name=name), default_timeout=120)
    at.session_state["version"] = version
    for course, school in [("math", "All"), ("both", "MS")]:
        at.session_state["course"], at.session_state["school"] = course, school
        at.run()
        assert not at.exception
        assert at.title


def test_dashboard_starts(app):
    assert not app.exception
    assert app.title[0].value == "Who should I meet first?"


def test_advisor_can_override(tmp_path, monkeypatch):
    monkeypatch.setattr(ui, "LOG_FILE", tmp_path / "log.csv")
    at = AppTest.from_string(VIEW_CODE.format(name="student"), default_timeout=120).run()
    next(s for s in at.selectbox if s.label == "Action").select("Counselling")
    at.button[0].click().run()
    assert not at.exception
    log = ui.read_log()
    assert log["advisor_action"].tolist() == ["Counselling"]
    assert log["dss_action"].tolist() == ["Tutoring"]


def test_single_student_form():
    at = AppTest.from_string(VIEW_CODE.format(name="new_students"), default_timeout=120).run()
    next(n for n in at.number_input if n.label == "First-period grade").set_value(4)
    at.button[0].click().run()
    assert not at.exception
    assert any("High" in m.value for m in at.metric)
