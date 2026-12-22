
import os
import json
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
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

from data_preprocessing import load_raw_data


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42
N_SPLITS = 5

THRESHOLDS = np.arange(0.05, 0.951, 0.01)

# Compare only these three thresholds on the test set.
THRESHOLDS_TO_COMPARE = [0.41, 0.44, 0.45]

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

MODEL_PATH = os.path.join(
    MODELS_DIR,
    "logistic_regression_threshold_experiment.pkl"
)

METRICS_PATH = os.path.join(
    MODELS_DIR,
    "threshold_experiment_metrics.json"
)


# ============================================================
# CREATE PREPROCESSING AND MODEL PIPELINE
# ============================================================

def create_pipeline(X):

    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_STATE
            )
        )
    ])


# ============================================================
# SELECT THRESHOLD BY MAXIMIZING F1-SCORE
# ============================================================

def select_threshold(y_true, probabilities):

    candidates = []

    for threshold in THRESHOLDS:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        precision = precision_score(
            y_true,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_true,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_true,
            predictions,
            zero_division=0
        )

        candidates.append({
            "threshold": float(threshold),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1)
        })

    return max(
        candidates,
        key=lambda item: (
            item["f1_score"],
            item["precision"],
            -abs(item["threshold"] - 0.50)
        )
    )


# ============================================================
# EVALUATE A SPECIFIC THRESHOLD
# ============================================================

def evaluate_at_threshold(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    return {
        "threshold": float(threshold),

        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),

        "precision": float(
            precision_score(
                y_true, predictions, zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true, predictions, zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                y_true, predictions, zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),

        "confusion_matrix": confusion_matrix(
            y_true, predictions
        ).tolist()
    }


# ============================================================
# PRINT METRICS
# ============================================================

def print_metrics(name, metrics):

    print(f"\n{name}")
    print("-" * 45)
    print(f"Threshold:  {metrics['threshold']:.2f}")
    print(f"Accuracy:   {metrics['accuracy']:.4f}")
    print(f"Precision:  {metrics['precision']:.4f}")
    print(f"Recall:     {metrics['recall']:.4f}")
    print(f"F1-score:   {metrics['f1_score']:.4f}")
    print(f"ROC-AUC:    {metrics['roc_auc']:.4f}")
    print("Confusion matrix:")
    print(np.array(metrics["confusion_matrix"]))


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    print("=" * 65)
    print("EMPYRICT AI - THRESHOLD COMPARISON")
    print("=" * 65)

    # 1. Load raw dataset
    X, y = load_raw_data()

    print("\nDataset loaded successfully.")
    print("Total employees:", len(X))
    print("Input features:", X.shape[1])

    print("\nAttrition distribution:")
    print(y.value_counts().sort_index())

    # 2. Create stratified train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\nTraining employees:", len(X_train))
    print("Test employees:", len(X_test))

    # --------------------------------------------------------
    # 3. Five-fold threshold stability check
    # --------------------------------------------------------

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    fold_thresholds = []
    fold_results = []

    print("\n" + "=" * 65)
    print("FIVE-FOLD THRESHOLD STABILITY CHECK")
    print("=" * 65)

    for fold_number, (train_indices, validation_indices) in enumerate(
        cv.split(X_train, y_train),
        start=1
    ):

        X_fold_train = X_train.iloc[train_indices]
        y_fold_train = y_train.iloc[train_indices]

        X_validation = X_train.iloc[validation_indices]
        y_validation = y_train.iloc[validation_indices]

        # Reserve a separate subset for threshold selection.
        X_fit, X_threshold, y_fit, y_threshold = train_test_split(
            X_fold_train,
            y_fold_train,
            test_size=0.25,
            random_state=RANDOM_STATE + fold_number,
            stratify=y_fold_train
        )

        selection_model = create_pipeline(X_fit)
        selection_model.fit(X_fit, y_fit)

        threshold_probabilities = (
            selection_model.predict_proba(X_threshold)[:, 1]
        )

        selected = select_threshold(
            y_threshold,
            threshold_probabilities
        )

        fold_threshold = selected["threshold"]
        fold_thresholds.append(fold_threshold)

        # Evaluate on the separate validation fold.
        fold_model = clone(create_pipeline(X_fold_train))

        fold_model.fit(
            X_fold_train,
            y_fold_train
        )

        validation_probabilities = (
            fold_model.predict_proba(X_validation)[:, 1]
        )

        validation_metrics = evaluate_at_threshold(
            y_validation,
            validation_probabilities,
            fold_threshold
        )

        fold_results.append({
            "fold": fold_number,
            "selected_threshold": fold_threshold,
            "threshold_selection_metrics": selected,
            "validation_metrics": validation_metrics
        })

        print(
            f"\nFold {fold_number}: "
            f"threshold={fold_threshold:.2f}, "
            f"selection F1={selected['f1_score']:.4f}, "
            f"validation F1={validation_metrics['f1_score']:.4f}"
        )

    # --------------------------------------------------------
    # 4. Threshold stability summary
    # --------------------------------------------------------

    median_threshold = float(np.median(fold_thresholds))
    mean_threshold = float(np.mean(fold_thresholds))
    std_threshold = float(np.std(fold_thresholds))

    print("\n" + "=" * 65)
    print("THRESHOLD STABILITY SUMMARY")
    print("=" * 65)

    print(
        "Fold thresholds:",
        [round(value, 2) for value in fold_thresholds]
    )

    print(f"Mean threshold:   {mean_threshold:.2f}")
    print(f"Median threshold: {median_threshold:.2f}")
    print(f"Threshold std:    {std_threshold:.3f}")

    # --------------------------------------------------------
    # 5. Train the experimental model
    # --------------------------------------------------------

    final_model = create_pipeline(X_train)
    final_model.fit(X_train, y_train)

    test_probabilities = (
        final_model.predict_proba(X_test)[:, 1]
    )

    # --------------------------------------------------------
    # 6. Compare ONLY 0.41, 0.44, and 0.45
    # --------------------------------------------------------

    comparison = {}

    print("\n" + "=" * 65)
    print("HELD-OUT TEST COMPARISON")
    print("=" * 65)

    for threshold in THRESHOLDS_TO_COMPARE:

        key = f"threshold_{threshold:.2f}"

        metrics = evaluate_at_threshold(
            y_test,
            test_probabilities,
            threshold
        )

        comparison[key] = metrics
        print_metrics(key.upper(), metrics)

    # --------------------------------------------------------
    # 7. Classification report at each threshold
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("CLASSIFICATION REPORTS")
    print("=" * 65)

    for threshold in THRESHOLDS_TO_COMPARE:

        predictions = (
            test_probabilities >= threshold
        ).astype(int)

        print(f"\nThreshold {threshold:.2f}")

        print(
            classification_report(
                y_test,
                predictions,
                labels=[0, 1],
                target_names=["No Attrition", "Attrition"],
                zero_division=0
            )
        )

    # --------------------------------------------------------
    # 8. Save experimental artifacts separately
    # --------------------------------------------------------

    joblib.dump(
        final_model,
        MODEL_PATH
    )

    results = {
        "experiment": "Comparison of thresholds 0.41, 0.44, 0.45",
        "random_state": RANDOM_STATE,
        "number_of_folds": N_SPLITS,
        "fold_thresholds": [
            float(value) for value in fold_thresholds
        ],
        "mean_threshold": mean_threshold,
        "median_threshold": median_threshold,
        "threshold_standard_deviation": std_threshold,
        "fold_results": fold_results,
        "test_metrics": comparison,
        "note": (
            "Exploratory results only. The same test split has been "
            "examined in previous experiments. Existing production "
            "artifacts are unchanged. The saved pipeline's predict() "
            "method retains the default 0.50 decision threshold."
        )
    }

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            results,
            file,
            indent=4
        )

    print("\n" + "=" * 65)
    print("EXPERIMENT COMPLETED")
    print("=" * 65)
    print("Experimental model saved to:")
    print(MODEL_PATH)
    print("\nMetrics saved to:")
    print(METRICS_PATH)
    print("\nExisting production artifacts were not modified.")


if __name__ == "__main__":
    main()
