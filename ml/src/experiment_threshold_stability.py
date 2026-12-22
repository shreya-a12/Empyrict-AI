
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


# ==================================================
# CONFIGURATION
# ==================================================
N_SPLITS = 5
TARGET_RECALL = 0.60
RANDOM_STATE = 42


# ==================================================
# 1. LOAD DATA
# ==================================================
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

X = X_train.reset_index(drop=True)
y = pd.Series(np.asarray(y_train)).reset_index(drop=True)

print("=" * 70)
print("EMPYRICT AI - THRESHOLD STABILITY EXPERIMENT")
print("=" * 70)
print(f"Training samples: {len(X)}")
print(f"Actual leavers: {int((y == 1).sum())}")
print(f"Target recall: {TARGET_RECALL:.0%}")
print(f"Outer folds: {N_SPLITS}")


# ==================================================
# 2. MODEL PIPELINE
# ==================================================
def create_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            random_state=RANDOM_STATE,
            max_iter=1000
        ))
    ])


# ==================================================
# 3. METRICS
# ==================================================
def evaluate(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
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
        "ROC_AUC": roc_auc_score(y_true, probabilities),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }


# ==================================================
# 4. SELECT THRESHOLD USING INNER VALIDATION DATA
# ==================================================
def select_threshold(X_outer_train, y_outer_train):
    X_inner_train, X_inner_val, y_inner_train, y_inner_val = (
        train_test_split(
            X_outer_train,
            y_outer_train,
            test_size=0.25,
            random_state=RANDOM_STATE,
            stratify=y_outer_train
        )
    )

    inner_model = create_model()
    inner_model.fit(X_inner_train, y_inner_train)

    val_probabilities = inner_model.predict_proba(
        X_inner_val
    )[:, 1]

    candidates = np.arange(0.05, 0.951, 0.01)
    candidate_rows = []

    for threshold in candidates:
        predictions = (
            val_probabilities >= threshold
        ).astype(int)

        candidate_rows.append({
            "Threshold": float(threshold),
            "Precision": precision_score(
                y_inner_val, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_inner_val, predictions, zero_division=0
            ),
            "F1": f1_score(
                y_inner_val, predictions, zero_division=0
            )
        })

    candidates_df = pd.DataFrame(candidate_rows)

    eligible = candidates_df[
        candidates_df["Recall"] >= TARGET_RECALL
    ].copy()

    if eligible.empty:
        # If the recall target is unreachable, choose the
        # highest recall, then precision, then F1.
        best_recall = candidates_df["Recall"].max()

        eligible = candidates_df[
            np.isclose(
                candidates_df["Recall"], best_recall
            )
        ].copy()

        fallback_used = True
    else:
        fallback_used = False

    eligible = eligible.sort_values(
        by=["Precision", "F1", "Threshold"],
        ascending=[False, False, False]
    )

    selected = eligible.iloc[0]

    return float(selected["Threshold"]), fallback_used


# ==================================================
# 5. OUTER STRATIFIED CROSS-VALIDATION
# ==================================================
outer_cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

fold_results = []

for fold, (train_idx, val_idx) in enumerate(
    outer_cv.split(X, y), start=1
):
    X_outer_train = X.iloc[train_idx]
    y_outer_train = y.iloc[train_idx]

    X_outer_val = X.iloc[val_idx]
    y_outer_val = y.iloc[val_idx]

    print(f"\nRunning fold {fold}/{N_SPLITS}...")

    # Baseline model: threshold fixed at 0.50.
    baseline_model = create_model()
    baseline_model.fit(X_outer_train, y_outer_train)

    baseline_prob = baseline_model.predict_proba(
        X_outer_val
    )[:, 1]

    baseline_metrics = evaluate(
        y_outer_val, baseline_prob, 0.50
    )

    fold_results.append({
        "Fold": fold,
        "Model": "Baseline LR",
        "Threshold": 0.50,
        "Fallback_Used": False,
        **baseline_metrics
    })

    # Threshold-tuned model: threshold chosen only
    # using data within the outer training fold.
    selected_threshold, fallback_used = select_threshold(
        X_outer_train, y_outer_train
    )

    tuned_model = create_model()
    tuned_model.fit(X_outer_train, y_outer_train)

    tuned_prob = tuned_model.predict_proba(
        X_outer_val
    )[:, 1]

    tuned_metrics = evaluate(
        y_outer_val,
        tuned_prob,
        selected_threshold
    )

    fold_results.append({
        "Fold": fold,
        "Model": "Threshold-Tuned LR",
        "Threshold": selected_threshold,
        "Fallback_Used": fallback_used,
        **tuned_metrics
    })

    print(
        f"  Selected threshold: {selected_threshold:.2f}"
        + (" (recall fallback)" if fallback_used else "")
    )
    print(
        f"  Baseline recall: {baseline_metrics['Recall']:.4f}"
    )
    print(
        f"  Tuned recall:    {tuned_metrics['Recall']:.4f}"
    )
    print(
        f"  Baseline F1:     {baseline_metrics['F1']:.4f}"
    )
    print(
        f"  Tuned F1:        {tuned_metrics['F1']:.4f}"
    )


# ==================================================
# 6. SUMMARIZE RESULTS
# ==================================================
results_df = pd.DataFrame(fold_results)

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC_AUC"
]

summary = results_df.groupby("Model")[metrics].agg(
    ["mean", "std"]
)

print("\n" + "=" * 70)
print("CROSS-VALIDATION METRICS: MEAN AND STANDARD DEVIATION")
print("=" * 70)
print(summary.round(4).to_string())

print("\n" + "=" * 70)
print("THRESHOLD STABILITY")
print("=" * 70)

tuned_results = results_df[
    results_df["Model"] == "Threshold-Tuned LR"
]

print(
    tuned_results[
        ["Fold", "Threshold", "Recall", "Precision", "F1",
         "Fallback_Used"]
    ].round(4).to_string(index=False)
)

print(
    "\nMean selected threshold:",
    round(tuned_results["Threshold"].mean(), 4)
)
print(
    "Threshold standard deviation:",
    round(tuned_results["Threshold"].std(ddof=1), 4)
)
print(
    "Folds where target recall was unreachable:",
    int(tuned_results["Fallback_Used"].sum())
)

# Sum confusion-matrix counts across outer validation folds.
print("\n" + "=" * 70)
print("TOTAL CONFUSION-MATRIX COUNTS")
print("=" * 70)

print(
    results_df.groupby("Model")[
        ["TN", "FP", "FN", "TP"]
    ].sum().to_string()
)


# ==================================================
# 7. SAVE RESULTS WITHOUT CHANGING PRODUCTION MODELS
# ==================================================
output_dir = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "models"
    )
)
os.makedirs(output_dir, exist_ok=True)

fold_path = os.path.join(
    output_dir,
    "threshold_stability_fold_results.csv"
)

summary_path = os.path.join(
    output_dir,
    "threshold_stability_summary.csv"
)

threshold_path = os.path.join(
    output_dir,
    "threshold_stability_thresholds.csv"
)

results_df.to_csv(fold_path, index=False)

summary_export = summary.copy()
summary_export.columns = [
    f"{metric}_{stat}"
    for metric, stat in summary_export.columns
]
summary_export.to_csv(summary_path)

tuned_results[
    ["Fold", "Threshold", "Recall", "Precision", "F1",
     "Fallback_Used"]
].to_csv(threshold_path, index=False)

print("\nSaved results:")
print(fold_path)
print(summary_path)
print(threshold_path)

print("\nExperiment completed.")
print("Production model files were not modified.")

