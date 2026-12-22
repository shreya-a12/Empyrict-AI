
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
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
TARGET_RECALL = 0.60
RANDOM_STATE = 42
VALIDATION_SIZE = 0.25

# ==================================================
# 1. LOAD TRAINING DATA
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

print("=" * 65)
print("EMPYRICT AI - RECALL-BASED THRESHOLD SELECTION")
print("=" * 65)
print(f"Training samples: {len(X)}")
print(f"Target recall: {TARGET_RECALL:.0%}")

# ==================================================
# 2. CREATE TRAINING AND VALIDATION SPLITS
# ==================================================
X_fit, X_val, y_fit, y_val = train_test_split(
    X,
    y,
    test_size=VALIDATION_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print(f"Model-training samples: {len(X_fit)}")
print(f"Validation samples: {len(X_val)}")
print(f"Actual leavers in validation: {int((y_val == 1).sum())}")

# ==================================================
# 3. TRAIN LOGISTIC REGRESSION
# ==================================================
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        random_state=RANDOM_STATE,
        max_iter=1000
    ))
])

model.fit(X_fit, y_fit)

# Probability that an employee belongs to class 1 (Yes).
probabilities = model.predict_proba(X_val)[:, 1]

# ==================================================
# 4. SEARCH FOR A SUITABLE THRESHOLD
# ==================================================
candidates = np.arange(0.05, 0.951, 0.01)
rows = []

for threshold in candidates:
    predictions = (probabilities >= threshold).astype(int)

    rows.append({
        "Threshold": round(float(threshold), 2),
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_val, predictions, zero_division=0
        )
    })

results = pd.DataFrame(rows)

eligible = results[
    results["Recall"] >= TARGET_RECALL
].copy()

print("\n" + "=" * 65)
print("THRESHOLD SEARCH")
print("=" * 65)

if eligible.empty:
    print(
        f"No tested threshold achieved recall >= "
        f"{TARGET_RECALL:.0%}."
    )
    print("Showing the threshold with the highest validation recall.")

    best_recall = results["Recall"].max()
    eligible = results[
        np.isclose(results["Recall"], best_recall)
    ].copy()

# Highest precision among thresholds meeting the recall target.
# Ties: higher F1, then higher threshold.
eligible = eligible.sort_values(
    by=["Precision", "F1", "Threshold"],
    ascending=[False, False, False]
)

best = eligible.iloc[0]
selected_threshold = float(best["Threshold"])

print(f"Selected threshold: {selected_threshold:.2f}")
print(f"Validation accuracy:  {best['Accuracy']:.4f}")
print(f"Validation precision: {best['Precision']:.4f}")
print(f"Validation recall:    {best['Recall']:.4f}")
print(f"Validation F1-score:  {best['F1']:.4f}")

# ==================================================
# 5. COMPARE WITH DEFAULT THRESHOLD
# ==================================================
def report_metrics(name, threshold):
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val, predictions, labels=[0, 1]
    ).ravel()

    print(f"\n{name}")
    print("-" * 40)
    print(f"Threshold: {threshold:.2f}")
    print(f"Accuracy:  {accuracy_score(y_val, predictions):.4f}")
    print(f"Precision: {precision_score(y_val, predictions, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_val, predictions, zero_division=0):.4f}")
    print(f"F1-score:  {f1_score(y_val, predictions, zero_division=0):.4f}")
    print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")

report_metrics("DEFAULT THRESHOLD", 0.50)
report_metrics("SELECTED THRESHOLD", selected_threshold)

# ROC-AUC is independent of the selected threshold.
auc = roc_auc_score(y_val, probabilities)
print(f"\nValidation ROC-AUC: {auc:.4f}")

# ==================================================
# 6. SAVE RESULTS SEPARATELY
# ==================================================
output_dir = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "models")
)
os.makedirs(output_dir, exist_ok=True)

results_path = os.path.join(
    output_dir, "recall_threshold_search.csv"
)
results.to_csv(results_path, index=False)

eligible_path = os.path.join(
    output_dir, "eligible_recall_thresholds.csv"
)
eligible.to_csv(eligible_path, index=False)

print("\nSaved threshold search results:")
print(results_path)
print(eligible_path)

print("\nExperiment complete.")
print("No production model files were changed.")
