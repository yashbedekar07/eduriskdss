"""Evaluation: model quality, advisor capacity, fairness and the zero-grade check."""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_score,
                             recall_score, roc_auc_score)

from .config import (COURSES, DEFAULT_CAPACITY, DEFAULT_MODEL, MODELS, SEED, VERSIONS,
                     describe)
from .data import PASS_MARK, ROOT, features_and_target
from .model import folds, make_model, oof_risk, recall_threshold, student_groups
from .pipeline import load_students

TABLES = ROOT / "reports" / "tables"
RANKINGS = {"with_G1": "DSS after first period", "no_grades": "DSS at start of year",
            "g1": "Ranking by G1 alone", "random": "Random selection"}


def _nested_flags(name, X, y, groups, seed):
    """Risk plus at-risk flag. The cut-off is tuned inside the training part only."""
    y = np.asarray(y)
    risk, flag = np.zeros(len(y)), np.zeros(len(y), int)
    for train, test in folds(X, y, groups, seed):
        inner = oof_risk(name, X.iloc[train], y[train], groups[train], seed)
        cut = recall_threshold(y[train], inner)
        model = make_model(name, X).fit(X.iloc[train], y[train])
        risk[test] = model.predict_proba(X.iloc[test])[:, 1]
        flag[test] = risk[test] >= cut
    return risk, flag


def _scores(y, risk, flag):
    return {"ROC-AUC": roc_auc_score(y, risk), "PR-AUC": average_precision_score(y, risk),
            "Recall": recall_score(y, flag), "Precision": precision_score(y, flag),
            "Flagged %": 100 * np.mean(flag)}


def model_comparison(repeats=3, models=tuple(MODELS), drop_zero_grades=False) -> pd.DataFrame:
    """Both models x both versions, plus the simple rule 'G1 below 10'. Mean over repeats."""
    df = load_students()
    if drop_zero_grades:
        df = df[df["G3"] > 0]
    groups, rows = student_groups(df), []
    for version in VERSIONS:
        X, y = features_and_target(df, version)
        for name in models:
            runs = []
            for r in range(repeats):
                risk, flag = _nested_flags(name, X, y, groups, SEED + r)
                runs.append({**_scores(y, risk, flag), "Brier": brier_score_loss(y, risk)})
            runs = pd.DataFrame(runs)
            rows.append({"Version": VERSIONS[version], "Model": MODELS[name], **runs.mean(),
                         "ROC-AUC sd": runs["ROC-AUC"].std()})
    simple = _scores(df["fail"], -df["G1"], (df["G1"] < PASS_MARK).astype(int))
    rows.append({"Version": VERSIONS["with_G1"], "Model": "Simple rule: G1 below 10", **simple})
    return pd.DataFrame(rows).round(3)


def expected_hits(y, score, k) -> float:
    """Failing students among the top k. Ties are shared out fairly (average over tie orders)."""
    y, score = np.asarray(y), np.asarray(score, float)
    k = min(k, len(y))
    cut = np.sort(score)[::-1][k - 1]
    above, tied = score > cut, score == cut
    return float(y[above].sum() + (k - above.sum()) * y[tied].mean())


def _risks(model_name, repeats):
    df = load_students()
    groups, out = student_groups(df), {}
    for version in VERSIONS:
        X, y = features_and_target(df, version)
        out[version] = [oof_risk(model_name, X, y, groups, SEED + r) for r in range(repeats)]
    return df, out


def capacity_curve(model_name=DEFAULT_MODEL, repeats=3, max_k=60) -> pd.DataFrame:
    """The advisor can meet k students of one course: how many failing students are reached?"""
    df, risks = _risks(model_name, repeats)
    rows = []
    for course in COURSES:
        mask = (df["course"] == course).to_numpy()
        y = df["fail"].to_numpy()[mask]
        for k in range(1, max_k + 1):
            hits = {v: np.mean([expected_hits(y, r[mask], k) for r in risks[v]]) for v in VERSIONS}
            hits["g1"] = expected_hits(y, -df["G1"].to_numpy()[mask], k)
            hits["random"] = k * y.mean()
            rows += [{"course": course, "slots": k, "ranking": RANKINGS[key], "reached": value,
                      "share of failing %": 100 * value / y.sum()} for key, value in hits.items()]
    return pd.DataFrame(rows).round(2)


def caseload_simulation(model_name=DEFAULT_MODEL, caseload=100, k=DEFAULT_CAPACITY,
                        draws=1000) -> pd.DataFrame:
    """A more realistic case: one advisor looks after 100 random students and can meet 20."""
    df, risks = _risks(model_name, 1)
    rng, rows = np.random.default_rng(SEED), []
    for course in COURSES:
        mask = (df["course"] == course).to_numpy()
        y = df["fail"].to_numpy()[mask]
        scores = {v: risks[v][0][mask] for v in VERSIONS}
        scores["g1"] = -df["G1"].to_numpy()[mask]
        reached, failing = {key: [] for key in RANKINGS}, []
        for _ in range(draws):
            pick = rng.choice(len(y), caseload, replace=False)
            failing.append(y[pick].sum())
            for key, score in scores.items():
                reached[key].append(expected_hits(y[pick], score[pick], k))
            reached["random"].append(k * y[pick].mean())
        for key, values in reached.items():
            low, high = np.percentile(values, [5, 95])
            rows.append({"Course": COURSES[course], "Ranking": RANKINGS[key],
                         "Failing in caseload": np.mean(failing), "Reached": np.mean(values),
                         "Reached, 5th pct": low, "Reached, 95th pct": high,
                         "Recall %": 100 * np.mean(values) / np.mean(failing),
                         "Precision %": 100 * np.mean(values) / k})
    return pd.DataFrame(rows).round(1)


def fairness(model_name=DEFAULT_MODEL) -> pd.DataFrame:
    """Does the warning work equally well for different groups?"""
    df, rows = load_students(), []
    groups = student_groups(df)
    names = {"sex": "Sex", "school": "School", "address": "Home area", "course": "Course"}
    for version in VERSIONS:
        X, y = features_and_target(df, version)
        _, flag = _nested_flags(model_name, X, y, groups, SEED)
        for column, label in names.items():
            for value in sorted(df[column].unique()):
                m = (df[column] == value).to_numpy()
                truth, f = y.to_numpy()[m], flag[m]
                rows.append({"Version": VERSIONS[version], "Group": label,
                             "Value": describe(column, value), "Enrolments": int(m.sum()),
                             "Fail rate %": 100 * truth.mean(), "Flagged %": 100 * f.mean(),
                             "Recall %": 100 * f[truth == 1].mean(),
                             "False alarm %": 100 * f[truth == 0].mean()})
    return pd.DataFrame(rows).round(1)


def calibration(model_name=DEFAULT_MODEL) -> pd.DataFrame:
    """When the DSS says 30% risk, do about 30% really fail?"""
    df, risks = _risks(model_name, 1)
    bins = [0, .1, .2, .3, .5, .7, 1.0]
    rows = []
    for version in VERSIONS:
        t = pd.DataFrame({"risk": risks[version][0], "fail": df["fail"].to_numpy()})
        t["band"] = pd.cut(t["risk"], bins, include_lowest=True,
                           labels=["0-10%", "10-20%", "20-30%", "30-50%", "50-70%", "70-100%"])
        g = t.groupby("band", observed=True).agg(n=("fail", "size"), predicted=("risk", "mean"),
                                                 observed=("fail", "mean"))
        rows.append(g.reset_index().assign(Version=VERSIONS[version]))
    out = pd.concat(rows)
    out[["predicted", "observed"]] = (100 * out[["predicted", "observed"]]).round(1)
    return out[["Version", "band", "n", "predicted", "observed"]]


def run_all(repeats=3) -> dict:
    """Run every evaluation and save the tables in reports/tables/."""
    steps = {
        "model_comparison": lambda: model_comparison(repeats),
        "zero_grade_check": lambda: model_comparison(repeats, drop_zero_grades=True),
        "capacity_curve": lambda: capacity_curve(repeats=repeats),
        "caseload_simulation": caseload_simulation,
        "fairness": fairness,
        "calibration": calibration,
    }
    TABLES.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, step in steps.items():
        print(f"  {name} ...", flush=True)
        out[name] = step()
        out[name].to_csv(TABLES / f"{name}.csv", index=False)
    return out
