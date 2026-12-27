"""Early-warning models, leakage-safe cross-validation and risk levels."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import HIGH_RISK, N_FOLDS, SEED, STUDENT_KEY, TARGET_RECALL

# Regularisation strength. scikit-learn 1.10 replaced C by alpha = 1 / C.
STRENGTH = {"alpha": 10.0} if "alpha" in LogisticRegression().get_params() else {"C": 0.1}


def make_model(name: str, X: pd.DataFrame) -> Pipeline:
    """Preprocessing + classifier. No class weights, so the probability stays readable as a risk."""
    numeric = list(X.select_dtypes("number").columns)
    categorical = [c for c in X.columns if c not in numeric]
    encoder = OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False)
    if name == "logreg":
        scaler, clf = StandardScaler(), LogisticRegression(**STRENGTH, max_iter=2000)
    elif name == "forest":
        scaler = "passthrough"
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=8, max_features=0.33,
                                     n_jobs=-1, random_state=SEED)
    else:
        raise ValueError(f"unknown model {name!r}")
    prep = ColumnTransformer([("num", scaler, numeric), ("cat", encoder, categorical)])
    return Pipeline([("prep", prep), ("clf", clf)])


def student_groups(df: pd.DataFrame) -> np.ndarray:
    """Same background answers = treated as the same student.

    366 students appear in both course files (same background answers). Without groups, a student could be in
    the training part with one course and in the test part with the other one.
    """
    return df.groupby(STUDENT_KEY).ngroup().to_numpy()


def folds(X, y, groups, seed=SEED, n_splits=N_FOLDS):
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(cv.split(X, y, groups))


def oof_risk(name, X, y, groups, seed=SEED) -> np.ndarray:
    """Out-of-fold risk: each student is scored by a model that never saw them."""
    y = np.asarray(y)
    risk = np.zeros(len(y))
    for train, test in folds(X, y, groups, seed):
        model = make_model(name, X).fit(X.iloc[train], y[train])
        risk[test] = model.predict_proba(X.iloc[test])[:, 1]
    return risk


def recall_threshold(y, risk, target=TARGET_RECALL) -> float:
    """Highest cut-off that still catches at least `target` of the failing students."""
    _, recall, cuts = precision_recall_curve(y, risk)
    return float(cuts[recall[:-1] >= target].max())


def risk_level(risk, medium_cut: float):
    """High / Medium / Low from the risk and the tuned medium cut-off."""
    risk = np.asarray(risk)
    high_cut = max(HIGH_RISK, medium_cut)
    return np.select([risk >= high_cut, risk >= medium_cut], ["High", "Medium"], "Low")
