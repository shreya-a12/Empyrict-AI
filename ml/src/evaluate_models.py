
import os
import json
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
from sklearn.model_selection import train_test_split

from data_preprocessing import load_raw_data


def evaluate_model(name, model, X_test, y_test):
    """
    Evaluate a pipeline using raw features.
    Preprocessing is handled inside the saved pipeline.
    """

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    results = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(
            precision_score(y_test, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, y_pred, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_test, y_pred, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "confusion_matrix": confusion_matrix(
            y_test, y_pred, labels=[0, 1]
        ).tolist()
    }

    print("\n" + "=" * 55)
    print(name)
    print("=" * 55)

    print(f"Accuracy  : {results['accuracy']:.4f}")
    print(f"Precision : {results['precision']:.4f}")
    print(f"Recall    : {results['recall']:.4f}")
    print(f"F1 Score  : {results['f1_score']:.4f}")
    print(f"ROC-AUC   : {results['roc_auc']:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["No Attrition", "Attrition"],
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(
        confusion_matrix(y_test, y_pred, labels=[0, 1])
    )

    return results


def main():
    # --------------------------------------------------
    # 1. Load raw data
    # --------------------------------------------------
    X, y = load_raw_data()

    # Use the same split as both new training scripts.
    # Do not call preprocess_data(), because it writes old artifacts.
    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # --------------------------------------------------
    # 2. Load new pipeline artifacts
    # --------------------------------------------------
    current_dir = os.path.dirname(
        os.path.abspath(__file__)
    )

    models_path = os.path.abspath(
        os.path.join(current_dir, "..", "models")
    )

    logistic_path = os.path.join(
        models_path,
        "logistic_regression_pipeline.pkl"
    )

    forest_path = os.path.join(
        models_path,
        "random_forest_pipeline.pkl"
    )

    if not os.path.exists(logistic_path):
        raise FileNotFoundError(
            f"Logistic Regression pipeline not found: {logistic_path}"
        )

    if not os.path.exists(forest_path):
        raise FileNotFoundError(
            f"Random Forest pipeline not found: {forest_path}"
        )

    logistic_model = joblib.load(logistic_path)
    random_forest_model = joblib.load(forest_path)

    print("\nEvaluating new preprocessing pipelines")
    print("Test samples:", len(X_test))
    print("Positive attrition cases:", int(y_test.sum()))

    # --------------------------------------------------
    # 3. Evaluate both models
    # --------------------------------------------------
    logistic_results = evaluate_model(
        "Logistic Regression Pipeline",
        logistic_model,
        X_test,
        y_test
    )

    random_forest_results = evaluate_model(
        "Random Forest Pipeline",
        random_forest_model,
        X_test,
        y_test
    )

    # --------------------------------------------------
    # 4. Compare results
    # --------------------------------------------------
    print("\n" + "=" * 65)
    print("MODEL COMPARISON")
    print("=" * 65)

    print(
        f"{'Metric':<15}"
        f"{'Logistic Regression':<23}"
        f"{'Random Forest':<18}"
    )
    print("-" * 65)

    metric_labels = {
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1_score": "F1 Score",
        "roc_auc": "ROC-AUC"
    }

    for key, label in metric_labels.items():
        print(
            f"{label:<15}"
            f"{logistic_results[key]:<23.4f}"
            f"{random_forest_results[key]:<18.4f}"
        )

    # --------------------------------------------------
    # 5. Identify the higher-F1 candidate
    # This is a comparison only, not a deployment decision.
    # --------------------------------------------------
    if (
        logistic_results["f1_score"]
        >= random_forest_results["f1_score"]
    ):
        candidate_name = "Logistic Regression"
        candidate_file = "logistic_regression_pipeline.pkl"
        candidate_results = logistic_results
    else:
        candidate_name = "Random Forest"
        candidate_file = "random_forest_pipeline.pkl"
        candidate_results = random_forest_results

    comparison = {
        "evaluation_type": (
            "Held-out split comparison; threshold=0.5"
        ),
        "test_size": 0.2,
        "random_state": 42,
        "test_samples": int(len(X_test)),
        "positive_test_cases": int(y_test.sum()),
        "selection_metric": "f1_score",
        "best_f1_candidate": candidate_name,
        "candidate_model_file": candidate_file,
        "deployment_updated": False,
        "logistic_regression": logistic_results,
        "random_forest": random_forest_results
    }

    # Save a separate comparison report.
    comparison_path = os.path.join(
        models_path,
        "pipeline_comparison_metrics.json"
    )

    with open(
        comparison_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(comparison, file, indent=4)

    print("\nHigher-F1 candidate:", candidate_name)
    print("Comparison report saved to:")
    print(comparison_path)

    print("\nExisting production artifacts were not changed.")
    print("No deployment model has been selected or replaced yet.")


if __name__ == "__main__":
    main()
