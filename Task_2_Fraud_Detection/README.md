# Fraud Detection Pipeline — DecodeLabs Project 2

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikitlearn&logoColor=white)
![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-0.12%2B-orange)
![pandas](https://img.shields.io/badge/pandas-2.2%2B-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.26%2B-013243?logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.8%2B-11557C)
![License](https://img.shields.io/badge/License-MIT-green)

A leak-free, imbalance-aware machine learning pipeline that detects
fraudulent credit card transactions in a dataset where fraud makes up
just **0.17%** of all rows — built as Project 2 (Supervised Learning
track) of the DecodeLabs Data Science Internship, Batch 2026.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Dataset Description](#dataset-description)
- [Technologies Used](#technologies-used)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Evaluation Metrics](#evaluation-metrics)
- [Visual Outputs](#visual-outputs)
- [Future Improvements](#future-improvements)
- [Author](#author)

---

## Project Overview

Most classification tutorials work with data that's reasonably balanced.
Real fraud data isn't — legitimate transactions can outnumber fraud by
several hundred to one, which breaks the usual instinct to reach for
accuracy as a scoreboard. This project builds a full pipeline around
that reality: SMOTE for class imbalance, Logistic Regression and Random
Forest as candidate models, `GridSearchCV` for tuning, and Precision /
Recall / F1 / ROC-AUC instead of accuracy for evaluation — all wired
together through `imblearn.pipeline.Pipeline` so that resampling never
leaks into the test set or a cross-validation fold.

## Problem Statement

> Build and tune a classification model to identify fraudulent
> transactions in a highly imbalanced dataset, using SMOTE to address
> class imbalance, Logistic Regression and Random Forest as candidate
> algorithms, and Precision / Recall / ROC-AUC — not accuracy — as the
> evaluation criteria.

A naive model that predicts "legitimate" for every transaction in this
dataset would score **99.83% accuracy** while catching **zero** fraud.
That single fact is the reason this project throws accuracy out
entirely and evaluates everything through the confusion matrix instead.

## Dataset Description

This project uses the **ULB Credit Card Fraud Detection dataset**
(originally published on Kaggle as `mlg-ulb/creditcardfraud`):

| | |
|---|---|
| Rows | 284,807 transactions |
| Fraud cases | 492 (0.172%) |
| Time span | Two days, September 2013 |
| Features | `Time`, `Amount`, and `V1`–`V28` (anonymized PCA components) |
| Target | `Class` (1 = fraud, 0 = legitimate) |
| Missing values | None |

`V1` through `V28` are the result of a PCA transformation applied to the
original transaction features, which were withheld for confidentiality.
`Time` (seconds since the first transaction) is engineered into an
`Hour` feature during preprocessing; `Amount` is used as-is.

**Getting the data:** the CSV is ~98 MB, which sits right at GitHub's
100 MB hard limit, so it isn't committed to this repository. Run the
included helper script to fetch it instead:

```bash
python download_data.py
```

or download `creditcard.csv` directly from
[Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and
place it in `dataset/creditcard.csv`.

## Technologies Used

- **Python 3.11+**
- **pandas** / **NumPy** — data loading and manipulation
- **scikit-learn** — `LogisticRegression`, `RandomForestClassifier`,
  `GridSearchCV`, evaluation metrics
- **imbalanced-learn** — `SMOTE`, leak-free `imblearn.pipeline.Pipeline`
- **matplotlib** / **seaborn** — visualizations
- **joblib** — model persistence
- **Jupyter Notebook**

## Project Structure

```
Task_2_Fraud_Detection/
│
├── notebook.ipynb              # Full analysis, sections 1-19
├── fraud_detection.py          # Modular, PEP8 script version
├── download_data.py            # Fetches creditcard.csv (not committed)
├── requirements.txt
├── README.md
├── .gitignore
│
├── dataset/
│   └── creditcard.csv          # Not committed — see Dataset Description
│
├── outputs/
│   ├── class_distribution.png
│   ├── correlation_heatmap.png
│   ├── confusion_matrix.png
│   ├── confusion_matrix_lr.png
│   ├── roc_curve.png
│   ├── precision_recall_curve.png
│   ├── feature_importance.png
│   └── classification_report.txt
│
└── models/
    └── random_forest.pkl       # Final tuned model
```

## Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd Task_2_Fraud_Detection

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download the dataset
python download_data.py
```

## Usage

**Option 1 — Notebook (recommended for exploring the analysis):**

```bash
jupyter notebook notebook.ipynb
```

Run all cells top to bottom. The Random Forest hyperparameter search is
the slowest step (a few minutes on a typical laptop, since it trains
several forests on ~450,000 SMOTE-resampled rows per fold) — everything
else runs in seconds.

**Option 2 — Script (recommended for reproducing outputs quickly):**

```bash
python fraud_detection.py
```

This runs the full pipeline end to end and writes every figure to
`outputs/`, the classification report to
`outputs/classification_report.txt`, and the tuned model to
`models/random_forest.pkl`.

**Loading the saved model:**

```python
import joblib

model = joblib.load("models/random_forest.pkl")
predictions = model.predict(new_transactions_df)
probabilities = model.predict_proba(new_transactions_df)[:, 1]
```

## Results

Both models were tuned with `GridSearchCV` (scoring on recall) inside an
`imblearn.pipeline.Pipeline`, so SMOTE never touches the test set or a
validation fold, then evaluated once on a held-out 20% test split.

| Model | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.053 | 0.874 | 0.100 | 0.962 |
| **Random Forest** | **0.542** | 0.821 | **0.653** | **0.981** |

**Random Forest is the model saved for deployment.** Both models catch a
similar share of fraud, but Logistic Regression's precision is so low
that the overwhelming majority of what it flags turns out to be
legitimate — a fraud review team using it would spend nearly all their
time chasing false alarms. Random Forest cuts that false-alarm rate
dramatically (precision more than 10x higher) while giving up very
little recall, which is the trade-off that actually matters for a
usable fraud detection system.

## Evaluation Metrics

Accuracy is intentionally left out of every table in this project. On a
dataset that's 99.83% one class, accuracy rewards a model for doing
nothing useful. Instead:

- **Precision** — of everything flagged as fraud, how much actually was?
  Drives how many false alarms a review team has to chase.
- **Recall** — of all the real fraud, how much did the model catch?
  Directly tied to financial loss from missed fraud.
- **F1-score** — harmonic mean of Precision and Recall, useful as a
  single number for comparing models.
- **ROC-AUC** — overall ability to rank fraud above legitimate
  transactions across all thresholds.
- **Confusion Matrix** — the ground truth behind all of the above.

## Visual Outputs

All figures below are generated by the notebook and script, and saved
into `outputs/`.

| Plot | Description |
|---|---|
| `class_distribution.png` | Legitimate vs. fraud counts (99.83% / 0.17%) |
| `correlation_heatmap.png` | Correlation across all PCA + engineered features |
| `confusion_matrix.png` | Random Forest confusion matrix on the test set |
| `confusion_matrix_lr.png` | Logistic Regression confusion matrix on the test set |
| `roc_curve.png` | ROC curve comparison, both models |
| `precision_recall_curve.png` | Precision-Recall curve comparison, both models |
| `feature_importance.png` | Top 15 Random Forest feature importances |

## Future Improvements

- Widen the `GridSearchCV` grids (more `C` and `max_depth` values, add
  `n_estimators=200/300`) and move to 5-fold cross-validation given more
  compute budget — this project used 3-fold (Logistic Regression) and
  2-fold (Random Forest) specifically to keep runtime reasonable.
- Try `XGBoost` or `LightGBM`, which often outperform Random Forest on
  tabular fraud data and train faster at this scale.
- Tune the decision threshold on the Random Forest's predicted
  probabilities instead of using the default 0.5 cutoff, since the
  Precision-Recall trade-off can be shifted without retraining.
- Compare SMOTE against alternative resamplers (`SMOTETomek`, `ADASYN`).
- Deploy the saved model behind a lightweight API and monitor precision
  drift over time, since fraud patterns evolve.

## Author

**Hamody** — Data Science Intern, DecodeLabs (Batch 2026)
Project 2 of the DecodeLabs Data Science Industrial Training Kit.

---

*Dataset credit: Machine Learning Group (ULB) — Andrea Dal Pozzolo,
Olivier Caelen, Reid A. Johnson, and Gianluca Bontempi, "Calibrating
Probability with Undersampling for Unbalanced Classification," IEEE
Symposium on Computational Intelligence and Data Mining (CIDM), 2015.*
