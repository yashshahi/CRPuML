# CRPuML — Credit Risk Prediction Using Machine Learning

![ROC-AUC curve](assets/roc_auc_curve.png)

An end-to-end machine learning pipeline for credit default classification, focusing on domain-driven feature engineering, missing-value preservation, and asymmetric cost-sensitive probability threshold optimization.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Data Preprocessing & Missing Value Strategy](#data-preprocessing--missing-value-strategy)
3. [Feature Engineering](#feature-engineering)
4. [Modeling & Evaluation](#modeling--evaluation)
5. [Decision Threshold Optimization](#decision-threshold-optimization)
6. [Repository Structure](#repository-structure)
7. [Installation & Usage](#installation--usage)
8. [Visualizations & Model Diagnostics](#visualizations--model-diagnostics)

---

## Project Overview

In consumer and retail lending, misclassifying a high-risk borrower (**Bad** credit) as creditworthy carries a substantially higher financial cost (principal loss) than rejecting a creditworthy borrower (**Good** credit, resulting in lost interest margin). 

**CRPuML** addresses this asymmetry by:
* Preserving structural missingness in financial account records rather than discarding valuable training rows.
* Engineering behavioral liquidity and lifecycle-burden ratios (`total_liquidity` and `duration_to_age`).
* Moving beyond the default `0.50` classification cutoff to calibrate decision thresholds aligned with lender risk appetite and capital recovery targets.

---

## Data Preprocessing & Missing Value Strategy

### Why Missing (`None` / `NaN`) Values Cannot Simply Be Deleted
In credit bureau and banking datasets (such as the German Credit dataset), missing values in `Saving accounts` and `Checking account` are **informative (Missing Not at Random — MNAR)** rather than random data-entry errors:

* **Severe Sample Loss:** Dropping all rows containing `NaN` values removes a substantial portion of the dataset (often ~35–48% of records in standard credit datasets), starving tree-based and linear models of statistical power and introducing selection bias toward banked applicants.

* **Loss of Risk Signal:** An unrecorded or absent savings/checking account frequently indicates an **unbanked or thin-file applicant**, which itself could correlates strongly with default behavior or can say that "no account at this bank" rather than zero wealth .

### Ordinal Encoding & Account Ownership Flags
Instead of row deletion or arbitrary mode imputation, account variables are mapped onto an **ordinal liquidity hierarchy** alongside explicit binary ownership indicators:

1. **Ordinal Mapping (`0` to `4`):**
   * `None` / `NaN` $\rightarrow$ `0` (No account / unrecorded)
   * `little` $\rightarrow$ `1`
   * `moderate` $\rightarrow$ `2`
   * `quite rich` $\rightarrow$ `3`
   * `rich` $\rightarrow$ `4`
2. **Binary Account Indicators (`has_saving`, `has_checking`):**
   * `has_saving`: `1` if `Saving accounts` is present (`> 0`), else `0`.
   * `has_checking`: `1` if `Checking account` is present (`> 0`), else `0`.

This dual representation allows the model to capture both the **step-change difference** between having an account versus being unbanked (`has_saving`, `has_checking`) and the **marginal protective effect** of higher balance tiers (`0` through `4`).

---

## Feature Engineering

To capture repayment capacity and borrower lifecycle stability beyond raw loan attributes, two domain-specific features are engineered:

### 1. `total_liquidity`

* **Definition:** A composite score combining the ordinal tiers of both `Saving accounts` and `Checking account` (e.g., `saving_ordinal + checking_ordinal`, or weighted liquidity buffer).

* **Why It Matters:** Evaluating checking or savings balances in isolation misses an applicant's true financial cushion. A borrower with low checking liquidity but substantial savings—or moderate balances across both—has a stronger buffer against short-term income shocks than someone with zero liquidity across all accounts. `total_liquidity` consolidates total accessible reserves into a single monotonic risk-mitigating signal.

### 2. `duration_to_age`

* **Definition:** Ratio of loan repayment duration (in months or converted to years) relative to the applicant's age:
  $$\text{duration\_to\_age} = \frac{\text{Duration}}{\text{Age}}$$


* **Why It Matters:** A 36- or 48-month loan commitment carries very different risk implications for a 21-year-old entry-level earner versus a 45-year-old established borrower. `duration_to_age` normalizes loan tenure against borrower life stage, capturing relative debt horizon burden and career stability in a single continuous ratio.

---

## Modeling & Evaluation

* **Algorithms Evaluated:[IN progress]** `[e.g., Logistic Regression, Random Forest, XGBoost, LightGBM — update with your trained models]`
* **Validation Strategy:** `[e.g., Stratified K-Fold Cross-Validation with Train/Test Split]`
* **Primary Metrics:** ROC-AUC, Precision-Recall AUC (PR-AUC), Bad Class Recall (Sensitivity), and Confusion Matrix Cost Analysis.

## XGBoost Evaluation & Performance (Cutoff = 0.35)

Evaluated on a stratified holdout test set of **200 applicants** (`140 Good`, `60 Bad`) using **XGBoost** at a tuned decision threshold of **0.35**:

### Classification Report
```text
              precision    recall  f1-score   support

    Good (0)       0.85      0.74      0.79       140
     Bad (1)       0.53      0.70      0.60        60

    accuracy                           0.72       200
   macro avg       0.69      0.72      0.70       200
weighted avg       0.76      0.72      0.73       200
```
---

## Decision Threshold Optimization

Standard classifiers default to a `0.50` probability cutoff, which assumes false positives and false negatives carry equal cost. In credit underwriting, using a tuned baseline cutoff (e.g., `~0.33–0.35`, approving `103` of `140` Good applicants in the test set while capturing significantly more defaults) provides a balanced risk-return operating point.

### When You Might Adjust the Cutoff Further

* **If you are a conservative lender (high principal loss per default):** Lower the cutoff slightly (around **0.28–0.30**) to push **Bad recall above 75–80%**, accepting a few more rejected Good applicants.
* **If you want higher loan volume (e.g., high-margin short-term lending):** Raise the cutoff slightly (**0.38–0.40**) to approve more than **103 of the 140** good applicants.

---

## Repository Structure

```text
CRPuML/
├── data/                   # Raw and processed credit datasets
├── notebooks/              # Exploratory data analysis, feature engineering & modeling notebooks
├── src/                    # Modular preprocessing, training, and evaluation scripts
├── app.py                 # streamlit web client
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation