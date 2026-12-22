
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from data_preprocessing import preprocess_data


RANDOM_STATE = 42
N_SPLITS = 5

# --------------------------------------------------
# 1. Load the existing training split
# --------------------------------------------------
# The held-out test set is deliberately not used here.
data = preprocess_data(verbose=False)

(
    X_train,
    X_test,
    X_train_scaled,
    X_test_scaled,
    y_train,
    y_test,
    saved_scaler,
    label_encoder
) = data

# Keep the cross-validation experiment independent of
# the existing production model artifacts.
X = X_train.reset_index(drop=True)
y = pd.Series(np.asarray(y_train)).reset_index(drop=True)

if not set(np.unique(y)).issubset({0, 1}):
    raise ValueError(
        "Expected binary labels: 0 = No attrition, 1 = Yes attrition."
    )

print("=" * 65)
print("EMPYRICT AI - STRATIFIED CROSS-VALIDATION")
print("=" * 65)
print(f"Training employees: {len(X)}")
print(f"Employees who left: {int((y == 1).sum())}")
print(f"Employees who stayed: {int((y == 0).sum())}")
print(f"Cross-validation folds: {N_SPLITS}")


# --------------------------------------------------
# 2. Define models
# --------------------------------------------------
def create_model(class_weight=None):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            random_state=RANDOM_STATE,
            max_iter=1000,
            class_weight=class_weight
        ))
    ])


# --------------------------------------------------
# 3. Define evaluation metrics
# --------------------------------------------------
def calculate_metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    return {
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_true, probabilities),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Threshold": threshold
    }


# --------------------------------------------------
# 4. Run stratified cross-validation
# --------------------------------------------------
outer_cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

results = []
fold_number = 0

for outer_train_idx, outer_val_idx in outer_cv.split(X, y):
    fold_number += 1

    X_fold_train = X.iloc[outer_train_idx]
    y_fold_train = y.iloc[outer_train_idx]

    X_fold_val = X.iloc[outer_val_idx]
    y_fold_val = y.iloc[outer_val_idx]

    print(f"\nRunning fold {fold_number}/{N_SPLITS}...")

    # --------------------------------------------------
    # A. Baseline Logistic Regression: threshold = 0.50
    # --------------------------------------------------
    baseline = create_model()
    baseline.fit(X_fold_train, y_fold_train)

    baseline_prob = baseline.predict_proba(X_fold_val)[:, 1]

    baseline_metrics = calculate_metrics(
        y_fold_val, baseline_prob, 0.50
    )

    results.append({
        "Fold": fold_number,
        "Model": "Baseline LR",
        **baseline_metrics
    })

    # --------------------------------------------------
    # B. Class-Weighted Logistic Regression
    # --------------------------------------------------
    weighted = create_model(class_weight="balanced")
    weighted.fit(X_fold_train, y_fold_train)

    weighted_prob = weighted.predict_proba(X_fold_val)[:, 1]

    weighted_metrics = calculate_metrics(
        y_fold_val, weighted_prob, 0.50
    )

    results.append({
        "Fold": fold_number,
        "Model": "Class-Weighted LR",
        **weighted_metrics
    })

    # --------------------------------------------------
    # C. Threshold tuning within the outer training fold
    # --------------------------------------------------
    # Select the threshold using an inner validation split.
    X_inner_train, X_inner_val, y_inner_train, y_inner_val = (
        train_test_split(
            X_fold_train,
            y_fold_train,
            test_size=0.25,
            random_state=RANDOM_STATE,
            stratify=y_fold_train
        )
    )

    inner_model = create_model()
    inner_model.fit(X_inner_train, y_inner_train)

    inner_prob = inner_model.predict_proba(X_inner_val)[:, 1]

    threshold_candidates = np.arange(0.20, 0.701, 0.01)
    best_threshold = 0.50
    best_f1 = -1
    best_precision = -1

    for threshold in threshold_candidates:
        inner_pred = (inner_prob >= threshold).astype(int)

        candidate_f1 = f1_score(
            y_inner_val, inner_pred, zero_division=0
        )
        candidate_precision = precision_score(
            y_inner_val, inner_pred, zero_division=0
        )

        # Maximize F1; use precision to break ties.
        if (
            candidate_f1 > best_f1
            or (
                np.isclose(candidate_f1, best_f1)
                and candidate_precision > best_precision
            )
        ):
            best_f1 = candidate_f1
            best_precision = candidate_precision
            best_threshold = float(threshold)

    # Refit on the complete outer training fold.
    tuned_model = create_model()
    tuned_model.fit(X_fold_train, y_fold_train)

    tuned_prob = tuned_model.predict_proba(X_fold_val)[:, 1]

    tuned_metrics = calculate_metrics(
        y_fold_val, tuned_prob, best_threshold
    )

    results.append({
        "Fold": fold_number,
        "Model": "Threshold-Tuned LR",
        **tuned_metrics
    })

    print(f"  Threshold selected inside fold: {best_threshold:.2f}")
    print(f"  Baseline F1: {baseline_metrics['F1']:.4f}")
    print(f"  Weighted F1: {weighted_metrics['F1']:.4f}")
    print(f"  Tuned F1:    {tuned_metrics['F1']:.4f}")


# --------------------------------------------------
# 5. Summarize the five folds
# --------------------------------------------------
results_df = pd.DataFrame(results)

metric_columns = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC-AUC"
]

summary = results_df.groupby("Model")[metric_columns].agg(
    ["mean", "std"]
)

print("\n" + "=" * 65)
print("CROSS-VALIDATION RESULTS: MEAN AND STANDARD DEVIATION")
print("=" * 65)
print(summary.round(4).to_string())

# Average confusion-matrix counts across folds.
confusion_summary = results_df.groupby("Model")[
    ["TN", "FP", "FN", "TP"]
].sum()

print("\n" + "=" * 65)
print("TOTAL CONFUSION-MATRIX COUNTS ACROSS FIVE FOLDS")
print("=" * 65)
print(confusion_summary.to_string())

# --------------------------------------------------
# 6. Save experiment results separately
# --------------------------------------------------
output_dir = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "models")
)
os.makedirs(output_dir, exist_ok=True)

fold_results_path = os.path.join(
    output_dir, "cross_validation_fold_results.csv"
)
summary_path = os.path.join(
    output_dir, "cross_validation_summary.csv"
)

results_df.to_csv(fold_results_path, index=False)

summary_export = summary.copy()
summary_export.columns = [
    f"{metric}_{statistic}"
    for metric, statistic in summary_export.columns
]
summary_export.to_csv(summary_path)

print("\nResults saved:")
print(fold_results_path)
print(summary_path)

print("\nExperiment completed.")
print("Existing production model files were not modified.")
