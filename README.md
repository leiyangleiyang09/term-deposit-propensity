# Term-deposit propensity model: from score to decision

End-to-end propensity modelling for a retail-banking offer, predicting whether a client subscribes to a **term
deposit** after a telemarketing call. Validated **out-of-time** throughout: problem framing, leakage checks, model iteration on earlier contacts tested on
later ones, explainability, calibration, a contact policy with a business case, a **fairness audit**, and the
**experiment design** needed to prove the model's incremental value.

Data: the UCI [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) dataset (41,188 telemarketing
contacts, May 2008 to Nov 2010, 11.3% take-up), the target `y` is term-deposit subscription. Rows are in
date order: the earliest 80% train the models and the latest 20% test them.

![Take-up rate and interest rates over time](plots/take_up_over_time.png)

## Key findings

| Question | Finding |
|---|---|
| Which model? | **Logistic regression.** Out-of-time ROC-AUC 0.748 vs 0.645 for gradient boosting. A random split would have reversed the choice (0.801 vs 0.816). One model both ranks and explains, so the reasons given match the score. |
| How well does it rank? | In the test period the top decile converts at 57% and the bottom decile at 8% (average 31%). The top 50% of scores reaches 76% of converters. |
| Are the probabilities right? | Not the level: 25% predicted vs 31% actual, because take-up rose from 6% to 31% as rates fell. A model trained on an earlier window has no skill on the next quarter (AUC 0.48), so recalibration on recent outcomes is part of the production process. |
| What drives the score? | Mostly *when* a customer was contacted. The 3-month Euribor rate alone reaches ROC-AUC 0.70 out-of-time (a previous-success business rule reaches 0.63), and the full model adds 0.05. Within a fixed macro-economic snapshot, AUC is about 0.59. |
| Is there a business case? | Modest. Take-up is far above the 10% break-even, so contacting everyone pays (\$137k). The model adds value by dropping the bottom 20% (\$139k, higher ROI) and under capacity limits (\$30k more than random at equal volume). |
| Is the contact policy fair by age? | Selection rates range from 76% (30-44) to 98% (60+). Removing `age` changes nothing because `job` is a proxy. Band-specific thresholds fitted on an earlier period do not transfer to the test period. |
| What would prove the model's value? | A randomised holdout among selected customers. At the policy's volume (6,590 selected) a 10% holdout detects an uplift of about 5 points. |

## Notebook contents

[`notebooks/term_deposit_propensity.ipynb`](notebooks/term_deposit_propensity.ipynb)

1. Data and target · 2. EDA · 3. Features, leakage (`duration` removed) and the out-of-time split, with the take-up vs interest-rate chart that
motivates it · 4. Model
iteration (baseline → logistic regression → random forest → gradient boosting) · **4b. Random vs out-of-time and
walk-forward validation** · **4c. Model decision** ·
5. Explainability: champion breakdown for one customer, grouped permutation importance, SHAP on gradient boosting · 6. Macro cohort diagnostic · 7. Calibration check · 8. Lift and gains ·
9. ROI and contact depth · **10. Fairness audit by age band** · **11. Experiment design (holdout, power, uplift)** ·
12. Summary of findings

## Caveats

- The ROI section uses illustrative unit economics ($8 per contact, $80 per conversion).
- Offline lift measures propensity, not uplift; every customer in the data was contacted.
- The organic take-up rate in the power calculations (30%) is an assumption.
- The target is term-deposit subscription, not a lending outcome. The workflow would transfer to home-lending
  propensity (application, refinance or rate-offer take-up); the numbers would not.

## How to run

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
# download bank-additional-full.csv from the UCI link above into data/
.venv/bin/jupyter lab notebooks/term_deposit_propensity.ipynb
```

The notebook runs top to bottom in under a minute and writes its charts to `plots/`.
