# Credit Card Fraud Detection

An end-to-end machine learning pipeline that detects fraudulent credit card transactions in a highly imbalanced dataset, with time-aware validation, class-imbalance experiments and a tuned fraud-alert threshold.

*MatSoc Winter Project, Dec 2024 – Jan 2025*

## Results at a glance

| Metric (held-out test set) | Value |
|---|---|
| PR-AUC | **0.779** |
| Recall | **0.75** (39 of 52 frauds caught) |
| Precision | 0.48 |
| Transactions flagged | 0.19% |

**Final model:** Random Forest (300 trees, class-weighted), 28 features, decision threshold 0.064.

## The problem

Only **492 of 284,807 transactions (0.17%)** are fraud. A model that never predicts fraud is 99.83% accurate and completely useless. Three decisions follow from this:

1. **Judge models by PR-AUC, not accuracy.** PR-AUC rewards only finding fraud.
2. **Validate by time, not randomly.** A deployed model always scores future transactions, so it is trained on the past and tested on the future.
3. **Tune the alert threshold.** The default 0.5 cut-off misses most fraud on imbalanced data. Missing a fraud costs more than a false alarm, so the threshold is chosen to favour recall.

## Dataset

- European cardholder transactions from September 2013, about 48 hours ([Kaggle / ULB](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud))
- 284,807 rows, 31 columns:
  - `Time`: seconds since the first transaction
  - `V1`–`V28`: PCA-transformed features, anonymised for privacy
  - `Amount`: transaction amount
  - `Class`: 1 = fraud, 0 = legitimate
- No missing values. 1,081 exact duplicate rows were kept, because without transaction IDs they can't be shown to be errors.

## Pipeline

| Step | What happens | Why |
|---|---|---|
| 1. Load and validate | Load the full dataset; checks stop the run if rows or columns are missing | An early version silently loaded a truncated file |
| 2. Temporal split | Oldest 70% train, next 15% validation, newest 15% test; test locked until the end | Mimics deployment and avoids learning from the future |
| 3. Feature ablation | Same model on four feature sets | Keep only what helps: `V1`–`V28` won |
| 4. Imbalance experiments | Class weights vs SMOTE vs Borderline-SMOTE vs random undersampling | Find the best way to handle 0.17% fraud |
| 5. Model comparison | Logistic Regression, Random Forest, XGBoost, LightGBM | Pick the best model by validation PR-AUC |
| 6. Hyperparameter tuning | XGBoost random search with time-ordered cross-validation | Make the comparison fair to boosting |
| 7. Threshold tuning | Sweep thresholds on validation, maximise F2 | Turn probabilities into fraud alerts, favouring recall |
| 8. Refit and test | Retrain on train + validation; score the test set once | An honest final estimate |
| 9. Explain and save | SHAP feature importance, error analysis, saved model artifacts | Interpretability and reuse |

## Key findings

- **Class weights beat resampling.** SMOTE, Borderline-SMOTE and undersampling (applied only to training data) did not outperform simple class weighting on tree models.
- **Random Forest beat tuned XGBoost** on validation PR-AUC (0.879 vs 0.861). Averaging many trees reduces overfitting with only 384 fraud examples in training.
- **Amount and time features didn't help.** The anonymised `V1`–`V28` features alone performed best.
- **Top drivers (SHAP):** `V14`, `V12`, `V10`, `V4`.
- **Missed frauds look normal to the model.** They received very low scores, so catching them needs new information (such as customer history) rather than a lower threshold.
- **Validation to test drop (0.88 → 0.78)** reflects few test frauds (52), selection on validation, and drift over time. That gap is why the test set was kept untouched.

## Repository structure

```
.
├── README.md
├── <notebook>.ipynb                 # full pipeline
├── creditcard.Rdata                 # dataset (download separately)
└── fraud_detection_artifacts/
    ├── final_fraud_model.joblib     # trained Random Forest
    ├── model_metadata.json          # threshold, features, settings
    ├── selected_features.json
    ├── final_test_metrics.csv
    ├── feature_importance.csv
    └── shap_importance.csv
```

## Getting started

```bash
pip install numpy pandas scikit-learn imbalanced-learn xgboost lightgbm shap matplotlib pyreadr joblib
```

1. Place `creditcard.Rdata` in the project root.
2. Run the notebook top to bottom. It finishes with a checklist that fails if any step or artifact is missing.

To score new transactions, use the notebook's `predict_fraud()` function. It loads the saved model and threshold, checks that the input has the required features, and returns the fraud probability, a 0/1 prediction and a decision (`ALLOW` or `FLAG_FOR_REVIEW`).

## Metrics used

| Metric | Meaning |
|---|---|
| Precision | Of flagged transactions, the share that were fraud |
| Recall | Of all frauds, the share that were caught |
| F1 | Balance of precision and recall |
| F2 | Like F1, but recall counts twice as much; used to choose the threshold |
| PR-AUC | Precision-recall trade-off across all thresholds; used to compare models |

## Limitations and future work

- **Small test set:** 52 frauds, so results are noisy. Add bootstrap confidence intervals and evaluate over several time windows.
- **Cost-based threshold:** choose the threshold by money lost to fraud vs cost of review, instead of F2.
- **Behaviour features:** with raw data, add features such as transactions per card in the last hour and amount vs the customer's usual spend.
- **Probability calibration:** make Random Forest scores behave like true probabilities.
- **Monitoring:** track drift in scores and alert rate after deployment, and retrain as new labels arrive.
