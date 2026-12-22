
import os
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from data_preprocessing import preprocess_data


# ============================================================
# LOAD THE SAME TRAIN-TEST SPLIT
# ============================================================

(
    X_train,
    X_test,
    X_train_scaled,
    X_test_scaled,
    y_train,
    y_test,
    scaler,
    label_encoder
) = preprocess_data(verbose=False)

print("=" * 65)
print("CLASS-WEIGHTED LOGISTIC REGRESSION EXPERIMENT")
print("=" * 65)

# Confirm the positive class is Attrition = Yes
print("\nEncoded classes:", list(label_encoder.classes_))
print("Positive class: Attrition = Yes (encoded as 1)")


# ============================================================
# TRAIN BASELINE MODEL
# ============================================================

baseline_model = LogisticRegression(
    random_state=42,
    max_iter=1000
)

baseline_model.fit(X_train_scaled, y_train)

baseline_predictions = baseline_model.predict(X_test_scaled)
baseline_probabilities = baseline_model.predict_proba(X_test_scaled)[:, 1]


# ============================================================
# TRAIN CLASS-WEIGHTED MODEL
# ============================================================

weighted_model = LogisticRegression(
    random_state=42,
    max_iter=1000,
    class_weight="balanced"
)

weighted_model.fit(X_train_scaled, y_train)

weighted_predictions = weighted_model.predict(X_test_scaled)
weighted_probabilities = weighted_model.predict_proba(X_test_scaled)[:, 1]


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate_model(name, y_true, y_pred, y_prob):

    results = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "F1 Score": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_true, y_prob)
    }

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    for metric, value in results.items():
        print(f"{metric:<15}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["No Attrition", "Attrition"],
            zero_division=0
        )
    )

    return results


# ============================================================
# COMPARE BOTH MODELS
# ============================================================

baseline_results = evaluate_model(
    "BASELINE LOGISTIC REGRESSION",
    y_test,
    baseline_predictions,
    baseline_probabilities
)

weighted_results = evaluate_model(
    "CLASS-WEIGHTED LOGISTIC REGRESSION",
    y_test,
    weighted_predictions,
    weighted_probabilities
)


# ============================================================
# COMPARISON TABLE
# ============================================================

print("\n" + "=" * 65)
print("EXPERIMENT COMPARISON")
print("=" * 65)

print(f"{'Metric':<15}{'Baseline':>15}{'Class-Weighted':>20}")
print("-" * 50)

for metric in baseline_results:
    print(
        f"{metric:<15}"
        f"{baseline_results[metric]:>15.4f}"
        f"{weighted_results[metric]:>20.4f}"
    )

print("\nExperiment completed.")
print("No existing production model was overwritten.")
