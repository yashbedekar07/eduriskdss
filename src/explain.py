"""SHAP explanations, added up to the original columns."""
import numpy as np
import pandas as pd
import shap


def _source_columns(model) -> list:
    """Original column behind each encoded column (Mjob_teacher -> Mjob)."""
    prep = model.named_steps["prep"]
    numeric, categorical = prep.transformers_[0][2], prep.transformers_[1][2]
    encoder = prep.named_transformers_["cat"]
    source = list(numeric)
    for column, cats, dropped in zip(categorical, encoder.categories_, encoder.drop_idx_):
        source += [column] * (len(cats) - (dropped is not None))
    return source


def shap_by_feature(model, X_background: pd.DataFrame, X: pd.DataFrame):
    """Return (contributions, base value).

    Positive = pushes the risk up for this student, compared with an average student.
    Unit: log-odds for logistic regression, probability for the random forest.
    """
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    encoded = prep.transform(X)
    if hasattr(clf, "coef_"):
        background = prep.transform(X_background)
        masker = shap.maskers.Independent(background, max_samples=len(background))
        explainer = shap.LinearExplainer(clf, masker)
        values, base = explainer.shap_values(encoded), explainer.expected_value
    else:
        explainer = shap.TreeExplainer(clf)
        values, base = explainer.shap_values(encoded), explainer.expected_value
        values = values[1] if isinstance(values, list) else values
        if values.ndim == 3:  # (students, features, classes) -> class "fail"
            values = values[:, :, 1]
        base = np.ravel(base)[-1]
    table = pd.DataFrame(np.asarray(values), index=X.index, columns=_source_columns(model))
    table = table.T.groupby(level=0, sort=False).sum().T
    return table[list(X.columns)], float(np.ravel(base)[0])
