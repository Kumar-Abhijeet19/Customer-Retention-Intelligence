# Customer Retention Intelligence System

An end-to-end machine learning and business intelligence solution for predicting customer churn and optimizing retention campaigns using transactional retail data.

## 1. Project Overview

Customer Retention Intelligence (CRI) helps businesses identify customers at risk of churn, estimate their potential business value, and prioritize retention campaigns under a limited marketing budget.

The system combines:
- Customer analytics and RFM segmentation
- Leakage-free chronological churn prediction
- Machine learning model comparison
- Retention budget optimization
- SHAP-based model explainability
- Population Stability Index (PSI) drift monitoring
- Bootstrap confidence intervals
- Interactive Streamlit business intelligence dashboard

## 2. Business Problem

Acquiring new customers can be more expensive than retaining existing ones. However, businesses often have limited retention budgets and cannot contact every customer.

CRI addresses three key questions:

1. Which customers are likely to churn?
2. Which customers are worth prioritizing?
3. How should a limited retention budget be allocated?

## 3. Dataset

**Dataset:** UCI Online Retail II

The dataset contains historical online retail transactions from December 2009 to December 2011.

Key characteristics:
- Original transactions: 1,067,371
- Countries represented: 43
- Unique customers identified in the original data: 5,942
- Valid cleaned sales transactions: 779,425
- Customers retained for customer-level modelling: 5,878

Missing customer identifiers are excluded from customer-level modelling, while their revenue impact is documented separately.

Raw dataset files are not included in this repository. Download the dataset from the UCI Machine Learning Repository and place the source files in `data/raw/`.

## 4. Data Processing

The cleaning pipeline handles:
- Missing customer identifiers
- Duplicate transactions
- Cancelled invoices
- Negative quantity adjustments
- Negative price adjustments
- Zero-price transactions
- Revenue reconciliation

Revenue is calculated as:

`Revenue = Quantity × Price`

The cleaned customer-level modelling dataset contains valid positive sales transactions.

## 5. Churn Definition and Leakage Prevention

The project uses a chronological customer snapshot approach.

- Feature window: Previous 180 days
- Prediction horizon: Next 90 days
- Eligible customers: Customers with at least one valid purchase in the previous 180 days
- Churn label: No valid purchase during the following 90 days

All predictive features are generated using information available at the prediction cutoff.

Training snapshots are included only when their complete 90-day outcome window has matured before the test cutoff.

Two chronological backtesting cutoffs are evaluated:
- June 2011
- September 2011

This prevents future information from entering the training dataset.

## 6. Machine Learning Models

Three approaches are compared:

1. Recency-based baseline
2. Logistic Regression
3. Histogram-based Gradient Boosting

Evaluation metrics:
- PR-AUC
- ROC-AUC
- Brier Score
- Calibration curves

### Model Results

| Cutoff | Model | PR-AUC | ROC-AUC | Brier |
|---|---|---:|---:|---:|
| June 2011 | Recency Baseline | 0.6395 | 0.6588 | 0.2320 |
| June 2011 | Logistic Regression | 0.7130 | 0.7477 | 0.2021 |
| June 2011 | Gradient Boosting | 0.7029 | 0.7476 | 0.2028 |
| September 2011 | Recency Baseline | 0.5450 | 0.6579 | 0.2383 |
| September 2011 | Logistic Regression | 0.6181 | 0.7344 | 0.2069 |
| September 2011 | Gradient Boosting | 0.6309 | 0.7442 | 0.2082 |

Logistic Regression performs best on June PR-AUC and Brier Score, while Gradient Boosting achieves the highest September PR