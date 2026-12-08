# Which customers should a telecom call to stop churn?

**Python · scikit-learn · Churn modelling · Campaign ROI**

> **Result:** _[fill in after running the notebook: e.g. "Calling the X % of customers with the highest churn score returns $Y net; calling everyone loses $Z."]_

## Business question

A churn model on its own does not tell the commercial team what to do. Every retention call costs money and every offer is a discount, also for customers who would have stayed anyway. I answer three questions:

1. Which customer profiles churn most?
2. How many customers should the campaign contact, and which ones, to maximise net profit?
3. How sensitive is that decision to the campaign's success rate?

## Data

[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d): 7,043 customers of a fictional telecom, with contract, services, charges and whether they left last month (26.5 % churn). Included in [`data/`](data/telco_churn.csv).

## Method

| Step | Where | What it does |
| --- | --- | --- |
| Clean | [`src/data.py`](src/data.py) | Fixes `TotalCharges` (blank for new customers) and encodes the target |
| Explore | [notebook §1](notebooks/churn_retention_roi.ipynb) | Churn rate by contract, payment method, internet service and tenure |
| Model | [`src/model.py`](src/model.py) | Logistic regression vs gradient boosting, compared by AUC on a 25 % hold-out |
| Decide | [`src/roi.py`](src/roi.py) | Profit curve: net profit of contacting the top X % by churn score |
| Stress-test | [notebook §4](notebooks/churn_retention_roi.ipynb) | Best decision under success rates from 15 % to 40 % |

Campaign assumptions (editable in the notebook): $5 per call, one free month offered to every customer contacted, 30 % of contacted churners stay, a saved customer stays 6 more months.

## Results

![Profit curve](images/profit_curve.png)

| Finding | Evidence |
| --- | --- |
| _Who churns most_ | _…_ |
| _Best model_ | _AUC …_ |
| _How many to call_ | _Top … % → $… net_ |
| _When the campaign stops paying_ | _Success rate below … %_ |

## Recommendation

_[fill in: the 3-4 line recommendation from the notebook's conclusion]_

## How to run it

```bash
pip install -r requirements.txt
jupyter notebook notebooks/churn_retention_roi.ipynb
```

Run all cells. The notebook saves the chart to `images/profit_curve.png`.

## Limitations

- Churn is observed in a single month, so the model ranks risk; it does not predict when a customer will leave.
- The value of a saved customer ignores margin: it uses revenue, so the real profit is lower.
- The success rate is an assumption; a small pilot campaign would measure it.

---
Lucía López Fuentes · [LinkedIn](https://linkedin.com/in/luciallf) · [Portfolio](https://luciallf.github.io)
