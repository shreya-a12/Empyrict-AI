
import os
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# ==================================================
# 1. LOAD RAW DATA WITHOUT SAVING PRODUCTION ARTIFACTS
# ==================================================
current_dir = os.path.dirname(os.path.abspath(__file__))

dataset_path = os.path.abspath(
    os.path.join(
        current_dir,
        "..",
        "..",
        "dataset",
        "WA_Fn-UseC_-HR-Employee-Attrition.csv"
    )
)

df = pd.read_csv(dataset_path)

df = df.drop(
    columns=[
        "EmployeeCount",
        "EmployeeNumber",
        "Over18",
        "StandardHours"
    ],
    errors="ignore"
)

X = df.drop(columns=["Attrition"])
y = (df["Attrition"] == "Yes").astype(int)

# Hold out a test set. Do not use it for threshold selection.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Reset indices to keep fold indexing straightforward.
X_train = X_train.reset_index(drop=True)
y_train = y_train.reset_index(drop=True)

numeric_columns = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_columns = X_train.select_dtypes(
    exclude=["number"]
).columns.tolist()

# ==================================================
# 2. PREPROCESSING AND MODEL PIPELINE
# ==================================================
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        drop="first",
        handle_unknown="ignore"
    ))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])

def create_model():
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            random_state=42,
            max_iter=1000
        ))
    ])

# ==================================================
# 3. THRESHOLD SELECTION
# ==================================================
def choose_threshold(X_fit, y_fit):
    X_inner_train, X_inner_val, y_inner_train, y_inner_val = (
        train_test_split(
            X_fit,
            y_fit,
            test_size=0.25,
            random_state=21,
            stratify=y_fit
        )
    )

    inner_model = create_model()
    inner_model.fit(X_inner_train, y_inner_train)

    probabilities = inner_model.predict_proba(X_inner_val)[:, 1]
    candidates = np.arange(0.05, 0.951, 0.01)

    rows = []
    for threshold in candidates:
        predictions = (probabilities >= threshold).astype(int)
        rows.append({
            "threshold": float(threshold),
            "precision": precision_score(
                y_inner_val, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_inner_val, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_inner_val, predictions, zero_division=0
            )
        })

    results = pd.DataFrame(rows)
    eligible = results[results["recall"] >= 0.60].copy()

    if eligible.empty:
        # Target not reached: choose highest recall first.
        max_recall = results["recall"].max()
        eligible = results[
            np.isclose(results["recall"], max_recall)
        ].copy()

    eligible = eligible.sort_values(
        ["precision", "f1", "threshold"],
        ascending=[False, False, False]
    )

    return float(eligible.iloc[0]["threshold"])

# ==================================================
# 4. OUTER CROSS-VALIDATION
# ==================================================
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

records = []

for fold, (train_idx, val_idx) in enumerate(
    cv.split(X_train, y_train), start=1
):
    X_fit = X_train.iloc[train_idx]
    y_fit = y_train.iloc[train_idx]

    X_val = X_train.iloc[val_idx]
    y_val = y_train.iloc[val_idx]

    # Baseline at fixed threshold 0.50.
    baseline = create_model()
    baseline.fit(X_fit, y_fit)
    baseline_prob = baseline.predict_proba(X_val)[:, 1]

    # Select threshold using only the outer training fold.
    threshold = choose_threshold(X_fit, y_fit)

    # Fit the tuned model on the full outer training fold.
    tuned = create_model()
    tuned.fit(X_fit, y_fit)
    tuned_prob = tuned.predict_proba(X_val)[:, 1]

    for name, probabilities, cutoff in [
        ("Baseline LR", baseline_prob, 0.50),
        ("Threshold-Tuned LR", tuned_prob, threshold)
    ]:
        predictions = (probabilities >= cutoff).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val, predictions, labels=[0, 1]
        ).ravel()

        records.append({
            "Fold": fold,
            "Model": name,
            "Threshold": cutoff,
            "Accuracy": accuracy_score(y_val, predictions),
            "Precision": precision_score(
                y_val, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_val, predictions, zero_division=0
            ),
            "F1": f1_score(
                y_val, predictions, zero_division=0
            ),
            "ROC_AUC": roc_auc_score(y_val, probabilities),
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp
        })

    print(
        f"Fold {fold}: selected threshold={threshold:.2f}"
    )

# ==================================================
# 5. REPORT AND SAVE CV RESULTS
# ==================================================
results = pd.DataFrame(records)

metrics = [
    "Accuracy", "Precision", "Recall", "F1", "ROC_AUC"
]

print("\nCROSS-VALIDATION MEAN METRICS")
print(
    results.groupby("Model")[metrics]
    .mean()
    .round(4)
    .to_string()
)

print("\nCROSS-VALIDATION STANDARD DEVIATIONS")
print(
    results.groupby("Model")[metrics]
    .std()
    .round(4)
    .to_string()
)

print("\nTOTAL CONFUSION MATRIX COUNTS")
print(
    results.groupby("Model")[["TN", "FP", "FN", "TP"]]
    .sum()
    .to_string()
)

output_dir = os.path.abspath(
    os.path.join(current_dir, "..", "models")
)
os.makedirs(output_dir, exist_ok=True)

output_path = os.path.join(
    output_dir,
    "clean_validation_results.csv"
)

results.to_csv(output_path, index=False)

print(f"\nResults saved to: {output_path}")
print("Production artifacts were not changed.")
print("The held-out test set was not used.")
