"""Turn churn scores into a retention campaign decision.

Every contacted customer gets the offer (free months), churner or not, because we cannot
tell them apart before the call. For each share of customers contacted (top X % by churn score):

    saved customers  = churners contacted × success_rate
    value saved      = monthly charge of saved customers × months_retained
    campaign cost    = contacted × cost_per_contact
                     + monthly charge of contacted × offer_months_free
    net profit       = value saved − campaign cost
"""
import numpy as np
import pandas as pd


def profit_curve(y_true, scores, monthly_charges, *, cost_per_contact: float, offer_months_free: float,
                 success_rate: float, months_retained: int, steps: int = 100) -> pd.DataFrame:
    order = np.argsort(-np.asarray(scores))
    y = np.asarray(y_true)[order]
    m = np.asarray(monthly_charges)[order]
    n = len(y)
    rows = []
    for pct in np.linspace(0, 1, steps + 1)[1:]:
        k = int(round(pct * n))
        churners = y[:k].sum()
        value = (y[:k] * m[:k]).sum() * success_rate * months_retained
        cost = k * cost_per_contact + m[:k].sum() * offer_months_free
        rows.append({"pct_contacted": round(pct * 100, 1), "contacted": k, "churners_reached": int(churners),
                     "pct_churners_reached": round(churners / y.sum() * 100, 1),
                     "customers_saved": round(churners * success_rate, 1), "value_saved": round(value, 0),
                     "campaign_cost": round(cost, 0), "net_profit": round(value - cost, 0)})
    return pd.DataFrame(rows)
