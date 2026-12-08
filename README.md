# What drives telecom churn, who will leave next, and who should we call?

**Python · scikit-learn · Churn modelling · Campaign ROI**

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luciallf/telco-churn-retention-roi/blob/main/notebooks/churn_retention_roi.ipynb)

> **Result:** _[fill in after running the notebook: e.g. "Calling the X % of customers with the highest churn score returns $Y net; calling everyone loses $Z."]_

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
| _Top 3 churn drivers_ | _…_ |
| _Best model_ | _AUC …, precision … and recall … at threshold 0.5_ |
| _Active customers at high risk_ | _… customers, $… monthly revenue_ |
| _How many to call_ | _Top … % → $… net_ |
| _When the campaign stops paying_ | _Success rate below … %_ |

## Recommendation

_[fill in: the 3-4 line recommendation from the notebook's conclusion]_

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
