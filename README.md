# What drives telecom churn, who will leave next, and who should we call?

**Python · scikit-learn · Churn modelling · Campaign ROI**

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luciallf/telco-churn-retention-roi/blob/main/notebooks/churn_retention_roi.ipynb)

> **Result:** churn is a first-year, month-to-month problem: 52.9 % of customers leave in their first 6 months. The model (AUC 0.845) flags **535 active customers at high risk, billing $42,711 a month**. Calling only the top 12 % by churn score returns **$4,427 net** on the test set; calling everyone loses about $60,000.

## Business question

A churn model on its own does not tell the commercial team what to do. Every retention call costs money and every offer is a discount, also for customers who would have stayed anyway. I answer three questions:

1. Which variables drive churn the most?
2. Which active customers are most likely to leave next?
3. How many of them should a retention campaign contact to maximise net profit, and how sensitive is that to its success rate?

## Data

[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d): 7,043 customers of a fictional telecom, with contract, services, charges and whether they left last month (26.5 % churn). Included in [`data/`](data/telco_churn.csv).

## Method

| Step | Where | What it does |
| --- | --- | --- |
| Clean | [`src/data.py`](src/data.py) | Fixes `TotalCharges` (blank for new customers) and encodes the target |
| Explore | [notebook §1](notebooks/churn_retention_roi.ipynb) | Churn rate by contract, payment method, internet service and tenure |
| Model | [`src/model.py`](src/model.py) | Logistic regression vs gradient boosting, compared by AUC on a 25 % hold-out |
| Drivers | [`src/drivers.py`](src/drivers.py) | Odds ratios (direction and size) and permutation importance (ranking) |
| Predict | [notebook §2c](notebooks/churn_retention_roi.ipynb) | Out-of-fold churn probability for every active customer, risk tiers and a scored list in `reports/` |
| Decide | [`src/roi.py`](src/roi.py) | Profit curve: net profit of contacting the top X % by churn score |
| Stress-test | [notebook §4](notebooks/churn_retention_roi.ipynb) | Best decision under success rates from 15 % to 40 % |

Campaign assumptions (editable in the notebook): $5 per call, one free month offered to every customer contacted, 30 % of contacted churners stay, a saved customer stays 6 more months.

## Results

![Churn drivers](images/churn_drivers.png)

![Profit curve](images/profit_curve.png)

| Finding | Evidence |
| --- | --- |
| Tenure is the strongest driver | Shuffling it drops AUC by 0.18 (next variable: 0.04). Churn is 52.9 % in the first 6 months, 9.5 % after 4 years |
| Month-to-month contracts and fibre raise churn | Odds ratio 1.8 each; two-year contracts 0.5. Churn: 42.7 % month-to-month vs 2.8 % two-year |
| A simple model is enough | Logistic regression AUC 0.847 vs 0.842 for gradient boosting; out-of-fold AUC 0.845, precision 0.66 and recall 0.55 at threshold 0.5 |
| Probabilities are well calibrated | High-risk tier: 64 % predicted vs 66 % actual churn |
| 535 active customers at high risk | $42,711 monthly revenue (13.5 % of active); all month-to-month, 86 % fibre, median tenure 10 months |
| Call the top 12 %, not everyone | 211 calls reach 33 % of churners and return $4,427 net on the 1,761-customer test set |
| Below 20 % success the campaign does not pay | At 40 % success, the best is the top 22 % (+$16,004) |

## Recommendation

1. **Target, don't blanket.** Call only the highest-risk customers ([scored list](reports/active_customers_at_risk.csv)); the free month given to customers who would have stayed is what makes mass campaigns lose money.
2. **Act on the first year.** An onboarding programme for months 1-6 and an offer to move month-to-month customers to a 12-month contract attack the two strongest drivers.
3. **Look into fibre.** Fibre customers pay more and churn more: review pricing and incident rates in that segment.
4. **Pilot first.** The return depends on the success rate, so measure it on a small group before scaling up.

## How to run it

```bash
pip install -r requirements.txt
jupyter notebook notebooks/churn_retention_roi.ipynb
```

Run all cells. The notebook saves the charts to `images/` and the scored list of active customers to `reports/active_customers_at_risk.csv`.

## Limitations

- Churn is observed in a single month, so the model ranks risk; it does not predict when a customer will leave.
- The value of a saved customer ignores margin: it uses revenue, so the real profit is lower.
- The success rate is an assumption; a small pilot campaign would measure it.

---
Lucía López Fuentes · [LinkedIn](https://linkedin.com/in/luciallf) · [Portfolio](https://luciallf.github.io)
