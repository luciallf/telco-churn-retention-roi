"""Churn models: a logistic regression baseline and a gradient boosting model."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build(kind: str, numeric: list[str], categorical: list[str]) -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])
    if kind == "logistic":
        clf = LogisticRegression(max_iter=1000)
    elif kind == "boosting":
        clf = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, random_state=42)
    else:
        raise ValueError(kind)
    return Pipeline([("pre", pre), ("clf", clf)])
