
import os
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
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
# 1. LOAD DATA
# ============================================================

(
    X_train,
    X_test,
    X_train_scaled,
    X_test_scaled,
    y_train,
    y_test,
    saved_scaler,
    label_encoder
) = preprocess_data(verbose=False)

print("=" * 70)
print("LOGISTIC REGRESSION: DECISION THRESHOLD EXPERIMENT")
print("=" * 70)

print("\nEncoded classes:", list(label_encoder.classes_))

if list(label_encoder.classes_) != ["No", "Yes"]:
    raise ValueError(
        "Expected encoded classes ['No', 'Yes']. "
        "Check target encoding before continuing."
    )

# Convert labels to NumPy arrays for consistent indexing.
y_train = np.asarray(y_train)
y_test = np.asarray(y_test)

# Use the raw, encoded feature data to construct a
# separate validation set from the training data.
X_train_inner, X_val, y_train_inner, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=21,
    stratify=y_train
)


# ============================================================
# 2. FIT PREPROCESSING ON INNER TRAINING DATA ONLY
# ============================================================

# Fit the scaler only on the inner training portion.
# This prevents validation data from influencing scaling.

scaler = StandardScaler()

X_train_inner_scaled = scaler.fit_transform(X_train_inner)
X_val_scaled = scaler.transform(X_val)


# ============================================================
# 3. TRAIN BASELINE MODEL FOR VALIDATION
# ============================================================

validation_model = LogisticRegression(
    random_state=42,
    max_iter=1000
)

validation_model.fit(X_train_inner_scaled, y_train_inner)

# Probability that each validation employee leaves.
val_probabilities = validation_model.predict_proba(
    X_val_scaled
)[:, 1]


# ============================================================
# 4. SELECT THRESHOLD USING VALIDATION DATA
# ============================================================

# The default threshold is 0.50.
# We select the threshold with the highest validation F1.
# The final test set is NOT used for threshold selection.

thresholds = np.arange(0.20, 0.701, 0.01)

validation_results = []

for threshold in thresholds:

    val_predictions = (
        val_probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_val,
        val_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        val_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        val_predictions,
        zero_division=0
    )

    validation_results.append({
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1
    })

# Select the highest F1 score.
# If tied, prefer the threshold with higher precision.
best_validation_result = max(
    validation_results,
    key=lambda row: (row["f1"], row["precision"])
)

best_threshold = best_validation_result["threshold"]

print("\n" + "=" * 70)
print("VALIDATION RESULTS")
print("=" * 70)

print(f"Validation employees: {len(y_val)}")
print(f"Default threshold   : 0.50")
print(f"Selected threshold  : {best_threshold:.2f}")
print(
    f"Validation precision: "
    f"{best_validation_result['precision']:.4f}"
)
print(
    f"Validation recall   : "
    f"{best_validation_result['recall']:.4f}"
)
print(
    f"Validation F1-score : "
    f"{best_validation_result['f1']:.4f}"
)


# ============================================================
# 5. RETRAIN ON THE COMPLETE TRAINING SET
# ============================================================

# Refit the scaler and model using the full training set.
# The test set remains untouched until final evaluation.

final_scaler = StandardScaler()

X_train_final_scaled = final_scaler.fit_transform(X_train)
X_test_final_scaled = final_scaler.transform(X_test)

final_model = LogisticRegression(
    random_state=42,
    max_iter=1000
)

final_model.fit(X_train_final_scaled, y_train)

test_probabilities = final_model.predict_proba(
    X_test_final_scaled
)[:, 1]


# ============================================================
# 6. EVALUATE BASELINE AND TUNED THRESHOLD ON TEST SET
# ============================================================

def evaluate_predictions(name, y_true, y_prob, threshold):

    y_pred = (y_prob >= threshold).astype(int)

    results = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "F1-score": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_true, y_prob)
    }

    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    print(f"Threshold: {threshold:.2f}")

    for metric, value in results.items():
        print(f"{metric:<15}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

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


baseline_test_results = evaluate_predictions(
    "BASELINE LOGISTIC REGRESSION",
    y_test,
    test_probabilities,
    0.50
)

tuned_test_results = evaluate_predictions(
    "THRESHOLD-TUNED LOGISTIC REGRESSION",
    y_test,
    test_probabilities,
    best_threshold
)


# ============================================================
# 7. FINAL COMPARISON
# ============================================================

print("\n" + "=" * 70)
print("FINAL TEST-SET COMPARISON")
print("=" * 70)

print(
    f"{'Metric':<15}"
    f"{'Baseline 0.50':>18}"
    f"{'Tuned Threshold':>20}"
)

print("-" * 53)

for metric in baseline_test_results:

    print(
        f"{metric:<15}"
        f"{baseline_test_results[metric]:>18.4f}"
        f"{tuned_test_results[metric]:>20.4f}"
    )

print("\nSelected threshold:", f"{best_threshold:.2f}")
print("\nExperiment completed.")
print("No production model or saved model artifact was overwritten.")
