
import os
import json
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score
)

from data_preprocessing import load_raw_data


def train_random_forest():
    # --------------------------------------------------
    # 1. Load raw data
    # --------------------------------------------------
    X, y = load_raw_data()

    print("\n==============================")
    print("Random Forest Training")
    print("==============================")

    print("\nDataset shape:", X.shape)
    print("\nTarget distribution:")
    print(y.value_counts().rename(index={0: "No", 1: "Yes"}))

    # --------------------------------------------------
    # 2. Split data before preprocessing
    # --------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\nTraining set:", X_train.shape)
    print("Testing set:", X_test.shape)

    # --------------------------------------------------
    # 3. Identify numerical and categorical columns
    # --------------------------------------------------
    numeric_features = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    # --------------------------------------------------
    # 4. Define preprocessing
    # Random Forest does not require feature scaling.
    # --------------------------------------------------
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median"))
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore"
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            )
        ]
    )

    # --------------------------------------------------
    # 5. Create preprocessing + Random Forest pipeline
    # --------------------------------------------------
    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=42,
                    class_weight="balanced",
                    n_jobs=-1
                )
            )
        ]
    )

    # --------------------------------------------------
    # 6. Train the complete pipeline
    # --------------------------------------------------
    print("\nTraining model...")

    model_pipeline.fit(X_train, y_train)

    # --------------------------------------------------
    # 7. Evaluate on held-out test data
    # --------------------------------------------------
    y_pred = model_pipeline.predict(X_test)
    y_prob = model_pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )
    roc_auc = roc_auc_score(y_test, y_prob)

    print("\n==============================")
    print("Random Forest Results")
    print("==============================")

    print(f"\nAccuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print(f"ROC-AUC   : {roc_auc:.4f}")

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

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

    # --------------------------------------------------
    # 8. Save as a new model artifact
    # --------------------------------------------------
    current_dir = os.path.dirname(
        os.path.abspath(__file__)
    )

    models_path = os.path.abspath(
        os.path.join(current_dir, "..", "models")
    )
    os.makedirs(models_path, exist_ok=True)

    model_path = os.path.join(
        models_path,
        "random_forest_pipeline.pkl"
    )

    joblib.dump(model_pipeline, model_path)

    metrics = {
        "model": "Random Forest Pipeline",
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc),
        "threshold": 0.5,
        "test_size": 0.2,
        "random_state": 42,
        "n_estimators": 200,
        "class_weight": "balanced"
    }

    metrics_path = os.path.join(
        models_path,
        "random_forest_pipeline_metrics.json"
    )

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\nPipeline saved successfully to:")
    print(model_path)

    print("\nMetrics saved to:")
    print(metrics_path)

    print(
        "\nExisting production model files were not overwritten."
    )


if __name__ == "__main__":
    train_random_forest()
