"""Which variables drive churn?

Two complementary views:
- Odds ratios from the logistic regression: direction and size of each effect, holding the rest constant.
- Permutation importance: how much the model's AUC drops when a variable is shuffled (any model).
"""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance


def odds_ratios(pipeline) -> pd.DataFrame:
    """Odds ratio per feature of a fitted logistic pipeline (numeric features are per 1 std. dev.)."""
    names = pipeline.named_steps["pre"].get_feature_names_out()
    coefs = pipeline.named_steps["clf"].coef_[0]
    df = pd.DataFrame({"feature": [n.split("__", 1)[1] for n in names], "coef": coefs})
    df["odds_ratio"] = np.exp(df["coef"])
    return df.sort_values("coef", ascending=False).reset_index(drop=True)


def permutation_ranking(pipeline, X, y, n_repeats: int = 10, seed: int = 42) -> pd.DataFrame:
    """Drop in AUC when each original column is shuffled; larger = more important."""
    r = permutation_importance(pipeline, X, y, scoring="roc_auc", n_repeats=n_repeats, random_state=seed)
    return (pd.DataFrame({"variable": X.columns, "auc_drop": r.importances_mean, "std": r.importances_std})
              .sort_values("auc_drop", ascending=False).reset_index(drop=True))


def risk_tier(p: pd.Series, high: float = 0.5, medium: float = 0.3) -> pd.Series:
    return pd.cut(p, [-0.01, medium, high, 1.0], labels=["Bajo", "Medio", "Alto"])
