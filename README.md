# Customer Retention Intelligence

Which customers are worth saving on a fixed retention budget? Built on the UCI Online Retail II dataset (Dec 2009 to Dec 2011).

**Live app:** https://customer-retention-intelligence-19.streamlit.app/

## Recommendation

Use the Expected Value policy and contact up to the top 20% of customers with positive expected value. On the September 2011 test window it earns an estimated £6,654 net (June: £8,702), while the recency and churn-only policies lose money. The biggest risk is that the 25% save rate is assumed, not measured: September needs about 14% just to break even, so run an A/B test first.

## Data cleaning and reconciliation

| Step | Rows | Revenue (£) |
|---|---:|---:|
| Original data (both sheets) | 1,067,371 | 19,287,250.57 |
| Removed: exact duplicates | 34,335 | 431,716.87 |
| Removed: missing Customer ID | 228,488 | 3,101,456.18 |
| Removed: cancellations | 19,104 | -1,462,050.61 |
| Removed: negative price adjustments | 5 | -158,676.14 |
| Removed: negative quantity adjustments | 3,393 | 0.00 |
| Removed: zero price | 2,621 | 0.00 |
| **Valid sales** | **779,425** | **17,374,804.27** |

5,878 unique customers remain.

- **Wholesale buyers:** kept, not capped or removed. They widen the profit intervals.
- **Multiple countries:** each customer snapshot uses the most frequent country.
- **Q4 seasonality:** churn rates differ strongly between windows (see below).

## Churn definition and backtest

- **Active:** at least one valid purchase in the 180 days before the cutoff. One-order customers are included, so recent new buyers are scored too.
- **Churn:** no valid purchase in the 90 days from the cutoff.
- **Cutoffs:** Jun, Sep, Dec 2010 and Mar, Jun, Sep 2011. Their 90-day label windows do not overlap.
- **Test windows:** June 2011 and September 2011. Training uses only snapshots whose label window ended before the test cutoff.
- **Features:** built from rows dated before the cutoff.
- **Late cancellations:** all cancellation rows are dropped, so a cancellation made after a cutoff cannot change any feature.
- **Checks:** `src/validate_backtest.py` and `tests/test_core.py` check the cutoff and label-window order. They do not test feature values directly.

## Model results (out of time)

| Test cutoff | Model | PR-AUC | ROC-AUC | Brier |
|---|---|---:|---:|---:|
| Jun 2011 | Recency baseline | 0.6395 | 0.6588 | 0.2322 |
| Jun 2011 | Logistic regression | 0.7156 | 0.7479 | 0.2018 |
| Jun 2011 | Gradient boosting | 0.7115 | 0.7540 | 0.2009 |
| Sep 2011 | Recency baseline | 0.5450 | 0.6579 | 0.2394 |
| Sep 2011 | Logistic regression | 0.6195 | 0.7352 | 0.2080 |
| Sep 2011 | Gradient boosting | 0.6198 | 0.7407 | 0.2082 |

Both models beat the baseline and are close to each other. Logistic regression is used for targeting because it is simpler to explain. Reliability charts are in `reports/`.

## Targeting on a budget

Assumptions: £15 cost per contact, 30% gross margin, 25% save rate, 20% contact capacity, expected spend = spend in the 90 days before the cutoff. The brief states cost in $; this project treats it as £ to match the data.

Expected net value = P(churn) × save rate × margin × expected spend − cost

Customers are ranked using predictions. Profit is then scored with the **actual** churn label.

| Policy | Jun 2011 net (£) | Sep 2011 net (£) |
|---|---:|---:|
| A. Recency | -7,980 | -8,325 |
| B. Churn only | -5,022 | -6,734 |
| C. Expected value | 8,702 | 6,654 |

95% bootstrap interval for policy C: June £5,303 to £13,234; September £2,250 to £14,170.

Recency loses the full contact cost because the longest-inactive customers had no spend in the previous 90 days.

## Monitoring and explainability

- **Drift (PSI):** only customer tenure shows significant drift (1.18 June, 1.04 September). A likely reason is that the data starts in Dec 2009, so observable tenure grows over time.
- **SHAP:** frequency, tenure and recency are the strongest drivers. These are model contributions, not causes.

## Limitations

- The save rate is assumed; there is no campaign or control-group data, so profit is not causal.
- Cancellations are removed but not netted against the original orders, so spend and revenue can be overstated.
- The sensitivity heatmap and the app's headline scenario cards are model-based expected values. The policy table and bootstrap use actual churn.
- Bootstrap resamples test customers only; it does not retrain the model.
- Only two test windows are available.

## Run it

```
pip install -r requirements.txt
```

Place `online_retail_II.xlsx` in `data/raw/`, then run:

```
python src/data_cleaning.py
python src/build_churn_dataset.py
python src/validate_backtest.py
python src/train_churn_models.py
python src/optimize_retention_budget.py
python src/bootstrap_validation.py
python src/sensitivity_analysis.py
python src/drift_detection.py
python src/model_explainability.py
python -m pytest tests
streamlit run app/app.py
```