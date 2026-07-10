"""
fraud_detection.py

End-to-end fraud detection pipeline for the DecodeLabs Project 2 assignment.

This script builds a leak-free, imbalance-aware classification pipeline on
the ULB Credit Card Fraud dataset. It trains a Logistic Regression model
and a Random Forest model, tunes both with GridSearchCV, and evaluates
them with Precision, Recall, F1, ROC-AUC and the confusion matrix instead
of raw accuracy, which is meaningless on a dataset that is 99.8% one
class.

Run it directly with:
    python fraud_detection.py

All figures are written to outputs/, the tuned Random Forest model is
saved to models/random_forest.pkl, and a text classification report is
written to outputs/classification_report.txt.
"""

import os
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# Keep the plots consistent across the whole project.
sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

DATA_PATH = os.path.join("dataset", "creditcard.csv")
OUTPUT_DIR = "outputs"
MODEL_DIR = "models"
RANDOM_STATE = 42


def load_dataset(path=DATA_PATH):
    """Load the raw transactions CSV into a DataFrame."""
    df = pd.read_csv(path)
    return df


def summarize_class_balance(df, target_col="Class"):
    """Return counts and percentages for the target column."""
    counts = df[target_col].value_counts()
    percentages = df[target_col].value_counts(normalize=True) * 100
    return counts, percentages


def plot_class_distribution(df, target_col="Class", save_path=None):
    """Bar chart showing just how skewed the two classes are."""
    counts = df[target_col].value_counts().sort_index()
    labels = ["Legitimate (0)", "Fraud (1)"]

    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar(labels, counts.values, color=["#3f7cac", "#e3564c"])
    ax.set_title("Class Distribution: Legitimate vs Fraudulent Transactions")
    ax.set_ylabel("Number of Transactions")

    for bar, count in zip(bars, counts.values):
        pct = count / counts.sum() * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{count:,}\n({pct:.3f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_correlation_heatmap(df, save_path=None):
    """Correlation heatmap across all numeric features."""
    corr = df.corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax, cbar_kws={"shrink": 0.7})
    ax.set_title("Correlation Heatmap of Transaction Features")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def clean_and_engineer_features(df):
    """
    Drop exact duplicate rows and turn the raw 'Time' column (seconds
    since the first transaction) into an 'Hour' column, which captures
    the reusable, cyclical part of that signal instead of a raw row
    index across a two-day window.
    """
    df = df.drop_duplicates().reset_index(drop=True)
    df["Hour"] = (df["Time"] // 3600) % 24
    df = df.drop(columns=["Time"])
    return df


def split_features_target(df, target_col="Class"):
    """Separate the feature matrix from the target vector."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y


def build_logistic_regression_pipeline():
    """
    Logistic Regression needs scaled inputs, so StandardScaler and SMOTE
    both live inside the pipeline. Because this is an imblearn pipeline,
    SMOTE only ever touches the training fold, never the validation fold.
    """
    steps = [
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ]
    return ImbPipeline(steps)


def build_random_forest_pipeline():
    """
    Tree-based models split on ordinal thresholds, so scaling would not
    change the tree structure at all. SMOTE still needs to be inside the
    pipeline to keep it isolated to the training fold.

    max_samples caps how many rows each tree bootstraps from the
    (SMOTE-balanced) training fold. With roughly 450k rows after
    resampling, letting every tree see the full set makes training
    unnecessarily slow without meaningfully improving the forest, so
    each tree is grown from a 30% bootstrap sample instead.
    """
    steps = [
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        (
            "classifier",
            RandomForestClassifier(
                max_samples=0.3, random_state=RANDOM_STATE, n_jobs=-1
            ),
        ),
    ]
    return ImbPipeline(steps)


def tune_model(pipeline, param_grid, X_train, y_train, scoring="recall", cv=5):
    """
    Run GridSearchCV with the resampling step safely nested inside every
    fold. Recall is used as the primary scoring metric because missing a
    fraudulent transaction is far costlier than flagging a legitimate one
    for review.
    """
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=scoring,
        cv=cv,
        n_jobs=-1,
        verbose=0,
    )
    search.fit(X_train, y_train)
    return search


def evaluate_model(model, X_test, y_test, model_name="Model"):
    """
    Compute Precision, Recall, F1 and ROC-AUC. Accuracy is intentionally
    left out of the summary dictionary since it is not a meaningful
    metric on data this imbalanced.
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": model_name,
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }
    return metrics, y_pred, y_proba


def plot_confusion_matrix(y_test, y_pred, model_name="Model", save_path=None):
    """Confusion matrix heatmap for a fitted model's predictions."""
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["Legitimate", "Fraud"]
    )
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format=",d")
    ax.set_title(f"Confusion Matrix - {model_name}")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_roc_curves(models_with_names, X_test, y_test, save_path=None):
    """Overlay ROC curves for every model passed in."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for model, name in models_with_names:
        RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax, name=name)

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Guess")
    ax.set_title("ROC Curve Comparison")
    ax.legend(loc="lower right")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_precision_recall_curves(models_with_names, X_test, y_test, save_path=None):
    """Overlay Precision-Recall curves, which are far more informative
    than ROC on an imbalanced dataset like this one."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for model, name in models_with_names:
        PrecisionRecallDisplay.from_estimator(model, X_test, y_test, ax=ax, name=name)

    ax.set_title("Precision-Recall Curve Comparison")
    ax.legend(loc="lower left")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_feature_importance(rf_model, feature_names, top_n=15, save_path=None):
    """Bar chart of the Random Forest's top feature importances."""
    importances = rf_model.named_steps["classifier"].feature_importances_
    importance_df = pd.DataFrame(
        {"feature": feature_names, "importance": importances}
    ).sort_values("importance", ascending=False).head(top_n)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(
        data=importance_df, x="importance", y="feature", ax=ax, color="#3f7cac"
    )
    ax.set_title(f"Top {top_n} Feature Importances - Random Forest")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig, importance_df


def save_classification_report(y_test, y_pred, model_name, save_path):
    """Append a model's classification report to a shared text file."""
    report = classification_report(
        y_test, y_pred, target_names=["Legitimate", "Fraud"]
    )
    with open(save_path, "a") as f:
        f.write(f"{'=' * 60}\n")
        f.write(f"Classification Report - {model_name}\n")
        f.write(f"{'=' * 60}\n")
        f.write(report)
        f.write("\n\n")


def main():
    """Run the full pipeline end to end from the command line."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("Loading dataset...")
    df = load_dataset()

    print("Cleaning data and engineering features...")
    rows_before = df.shape[0]
    df = clean_and_engineer_features(df)
    print(f"Dropped {rows_before - df.shape[0]} duplicate rows")
    print("Added 'Hour' feature, dropped raw 'Time' column")

    print("Class balance:")
    counts, pct = summarize_class_balance(df)
    print(counts)
    print(pct.round(3))

    plot_class_distribution(
        df, save_path=os.path.join(OUTPUT_DIR, "class_distribution.png")
    )
    plot_correlation_heatmap(
        df, save_path=os.path.join(OUTPUT_DIR, "correlation_heatmap.png")
    )

    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    report_path = os.path.join(OUTPUT_DIR, "classification_report.txt")
    if os.path.exists(report_path):
        os.remove(report_path)

    # --- Logistic Regression ---
    print("Tuning Logistic Regression...")
    lr_pipeline = build_logistic_regression_pipeline()
    lr_grid = {
        "smote__k_neighbors": [5],
        "classifier__C": [0.01, 0.1, 1.0, 10.0],
    }
    lr_search = tune_model(lr_pipeline, lr_grid, X_train, y_train, cv=3)
    lr_best = lr_search.best_estimator_
    print("Best LR params:", lr_search.best_params_)

    lr_metrics, lr_pred, lr_proba = evaluate_model(
        lr_best, X_test, y_test, "Logistic Regression"
    )
    save_classification_report(y_test, lr_pred, "Logistic Regression", report_path)
    plot_confusion_matrix(
        y_test,
        lr_pred,
        "Logistic Regression",
        save_path=os.path.join(OUTPUT_DIR, "confusion_matrix_lr.png"),
    )

    # --- Random Forest ---
    print("Tuning Random Forest...")
    rf_pipeline = build_random_forest_pipeline()
    rf_grid = {
        "smote__k_neighbors": [5],
        "classifier__n_estimators": [100],
        "classifier__max_depth": [10, 20],
    }
    rf_search = tune_model(rf_pipeline, rf_grid, X_train, y_train, cv=2)
    rf_best = rf_search.best_estimator_
    print("Best RF params:", rf_search.best_params_)

    rf_metrics, rf_pred, rf_proba = evaluate_model(
        rf_best, X_test, y_test, "Random Forest"
    )
    save_classification_report(y_test, rf_pred, "Random Forest", report_path)
    plot_confusion_matrix(
        y_test,
        rf_pred,
        "Random Forest",
        save_path=os.path.join(OUTPUT_DIR, "confusion_matrix.png"),
    )

    # --- Comparison plots ---
    models_with_names = [(lr_best, "Logistic Regression"), (rf_best, "Random Forest")]
    plot_roc_curves(
        models_with_names,
        X_test,
        y_test,
        save_path=os.path.join(OUTPUT_DIR, "roc_curve.png"),
    )
    plot_precision_recall_curves(
        models_with_names,
        X_test,
        y_test,
        save_path=os.path.join(OUTPUT_DIR, "precision_recall_curve.png"),
    )
    plot_feature_importance(
        rf_best,
        X.columns,
        save_path=os.path.join(OUTPUT_DIR, "feature_importance.png"),
    )

    comparison = pd.DataFrame([lr_metrics, rf_metrics]).set_index("model")
    print("\nModel comparison:")
    print(comparison.round(4))

    joblib.dump(rf_best, os.path.join(MODEL_DIR, "random_forest.pkl"))
    print(f"\nSaved best model to {MODEL_DIR}/random_forest.pkl")


if __name__ == "__main__":
    main()
