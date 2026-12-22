
import os
import joblib
import pandas as pd


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

MODELS_PATH = os.path.abspath(
    os.path.join(CURRENT_DIR, "..", "models")
)

DATASET_PATH = os.path.abspath(
    os.path.join(
        CURRENT_DIR,
        "..",
        "..",
        "dataset",
        "WA_Fn-UseC_-HR-Employee-Attrition.csv"
    )
)

# Production decision threshold: 0.50
# Probability >= 0.50 -> predicted attrition
# Probability < 0.50  -> predicted no attrition
ATTRITION_THRESHOLD = 0.50

# Use the new preprocessing pipeline.
MODEL_PATH = os.path.join(
    MODELS_PATH,
    "logistic_regression_pipeline.pkl"
)


# ============================================================
# LOAD MODEL
# ============================================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Trained model pipeline not found: {MODEL_PATH}\n"
        "Run: python ml/src/train_logistic_regression.py"
    )

model = joblib.load(MODEL_PATH)

if not hasattr(model, "predict_proba"):
    raise TypeError(
        "The loaded model must support predict_proba()."
    )

if not hasattr(model, "named_steps"):
    raise TypeError(
        "Expected a scikit-learn Pipeline with named steps."
    )

if "preprocessor" not in model.named_steps:
    raise ValueError(
        "The loaded pipeline must contain a preprocessor step."
    )

if "classifier" not in model.named_steps:
    raise ValueError(
        "The loaded pipeline must contain a classifier step."
    )

classifier = model.named_steps["classifier"]

if not hasattr(classifier, "classes_"):
    raise ValueError(
        "The classifier must be fitted before predictions."
    )

MODEL_CLASSES = list(classifier.classes_)

if 0 not in MODEL_CLASSES or 1 not in MODEL_CLASSES:
    raise ValueError(
        "Expected model classes 0 (No Attrition) "
        "and 1 (Attrition)."
    )

ATTRITION_INDEX = MODEL_CLASSES.index(1)
STAYING_INDEX = MODEL_CLASSES.index(0)


# ============================================================
# PREPARE RAW INPUT
# ============================================================

def preprocess_input(df):
    """
    Validate raw employee features.

    The saved sklearn pipeline handles imputation,
    encoding, and scaling internally.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if df.empty:
        raise ValueError(
            "Input DataFrame cannot be empty."
        )

    df = df.copy()

    # Remove target if present.
    df = df.drop(
        columns=["Attrition"],
        errors="ignore"
    )

    # Remove columns excluded during training.
    df = df.drop(
        columns=[
            "EmployeeCount",
            "EmployeeNumber",
            "Over18",
            "StandardHours"
        ],
        errors="ignore"
    )

    preprocessor = model.named_steps["preprocessor"]

    expected_features = list(
        preprocessor.feature_names_in_
    )

    missing_features = [
        column
        for column in expected_features
        if column not in df.columns
    ]

    extra_features = [
        column
        for column in df.columns
        if column not in expected_features
    ]

    if missing_features:
        raise ValueError(
            "Input is missing required employee features: "
            + ", ".join(missing_features)
        )

    if extra_features:
        raise ValueError(
            "Input contains unexpected features: "
            + ", ".join(extra_features)
        )

    # Preserve the feature order used during training.
    return df[expected_features]


# ============================================================
# PREDICTION LOGIC
# ============================================================

def predict_from_probabilities(probabilities):
    """
    Convert attrition probabilities into binary predictions.

    Probability >= 0.50 -> 1 (Attrition)
    Probability < 0.50  -> 0 (No Attrition)
    """

    probabilities = pd.Series(probabilities, dtype=float)

    if probabilities.isna().any():
        raise ValueError(
            "Probabilities cannot contain missing values."
        )

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise ValueError(
            "Probabilities must be between 0 and 1."
        )

    return (
        probabilities.to_numpy() >= ATTRITION_THRESHOLD
    ).astype(int)


# ============================================================
# RISK LEVEL
# ============================================================

def classify_risk(probability):
    """
    Classify risk using attrition probability as a percentage.

    These project-defined risk bands are separate from
    the 0.50 binary classification threshold.
    """

    if probability < 30:
        return "Low"

    elif probability < 70:
        return "Medium"

    return "High"


# ============================================================
# HR RECOMMENDATION
# ============================================================

def generate_recommendation(probability):
    """
    Generate a supportive recommendation based on estimated risk.
    """

    if probability < 30:
        return (
            "The model estimates relatively low attrition risk. "
            "Continue regular employee engagement and check-ins."
        )

    elif probability < 70:
        return (
            "The model estimates moderate attrition risk. "
            "Consider a supportive check-in to understand "
            "the employee's needs and concerns."
        )

    return (
        "The model estimates elevated attrition risk. "
        "Consider a confidential, supportive HR conversation "
        "before deciding on any intervention."
    )


# ============================================================
# SINGLE EMPLOYEE PREDICTION
# ============================================================

def predict_single_employee(df):
    """
    Predict attrition for exactly one employee.

    Returns prediction, probabilities, risk level,
    decision threshold, and HR recommendation.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if len(df) != 1:
        raise ValueError(
            "Single prediction requires exactly one employee row."
        )

    processed_data = preprocess_input(df)

    probabilities = model.predict_proba(processed_data)

    probability_leaving = float(
        probabilities[0, ATTRITION_INDEX]
    )

    probability_staying = float(
        probabilities[0, STAYING_INDEX]
    )

    prediction = int(
        predict_from_probabilities(
            [probability_leaving]
        )[0]
    )

    leaving_percent = round(
        probability_leaving * 100, 2
    )

    staying_percent = round(
        probability_staying * 100, 2
    )

    return {
        "Prediction": (
            "Yes" if prediction == 1 else "No"
        ),
        "Decision_Threshold": ATTRITION_THRESHOLD,
        "Probability_Leaving": leaving_percent,
        "Probability_Staying": staying_percent,
        "Risk_Level": classify_risk(leaving_percent),
        "Recommendation": generate_recommendation(
            leaving_percent
        )
    }


# ============================================================
# BULK EMPLOYEE PREDICTION
# ============================================================

def predict_bulk_employees(df):
    """
    Predict attrition for multiple employees.

    Returns a copy of the original data with prediction
    results added. The target column is not used as input.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if df.empty:
        raise ValueError(
            "Input DataFrame cannot be empty."
        )

    processed_data = preprocess_input(df)

    probabilities = model.predict_proba(processed_data)

    probability_leaving = (
        probabilities[:, ATTRITION_INDEX]
    )

    probability_staying = (
        probabilities[:, STAYING_INDEX]
    )

    # Use exactly the same threshold as single predictions.
    predictions = predict_from_probabilities(
        probability_leaving
    )

    result = df.copy()

    result["Prediction"] = [
        "Yes" if prediction == 1 else "No"
        for prediction in predictions
    ]

    result["Decision_Threshold"] = ATTRITION_THRESHOLD

    result["Probability_Leaving"] = (
        probability_leaving * 100
    ).round(2)

    result["Probability_Staying"] = (
        probability_staying * 100
    ).round(2)

    result["Risk_Level"] = [
        classify_risk(probability)
        for probability in probability_leaving * 100
    ]

    result["Recommendation"] = [
        generate_recommendation(probability)
        for probability in probability_leaving * 100
    ]

    return result


# ============================================================
# MAIN: TESTING
# ============================================================

if __name__ == "__main__":

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    dataset = pd.read_csv(DATASET_PATH)

    # Use an example employee without passing the true
    # Attrition label into the prediction features.
    sample_employee = dataset.drop(
        columns=["Attrition"]
    ).iloc[[0]]

    print("\nEmpyrict AI - Baseline Logistic Regression")
    print("=" * 60)
    print(f"Model: {os.path.basename(MODEL_PATH)}")
    print(f"Decision threshold: {ATTRITION_THRESHOLD:.2f}")

    print("\nSingle Employee Prediction")
    print("=" * 60)

    single_prediction = predict_single_employee(
        sample_employee
    )

    for key, value in single_prediction.items():
        print(f"{key}: {value}")

    print("\nBulk Employee Prediction")
    print("=" * 60)

    bulk_prediction = predict_bulk_employees(
        sample_employee
    )

    print(
        bulk_prediction[
            [
                "Prediction",
                "Decision_Threshold",
                "Probability_Leaving",
                "Probability_Staying",
                "Risk_Level",
                "Recommendation"
            ]
        ].to_string(index=False)
    )
