
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


# ============================================================
# PATH CONFIGURATION
# ============================================================

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.abspath(
    os.path.join(
        CURRENT_DIR,
        "..",
        "..",
        "dataset",
        "WA_Fn-UseC_-HR-Employee-Attrition.csv"
    )
)

MODELS_PATH = os.path.abspath(
    os.path.join(CURRENT_DIR, "..", "models")
)

UNNECESSARY_COLUMNS = [
    "EmployeeCount",
    "EmployeeNumber",
    "Over18",
    "StandardHours"
]


# ============================================================
# HELPER FUNCTION
# ============================================================

def load_dataset():
    """
    Load the employee attrition dataset and validate its
    existence and required target column.
    """

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f"Dataset not found at: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    if "Attrition" not in df.columns:
        raise ValueError(
            "The dataset must contain an 'Attrition' column."
        )

    return df


# ============================================================
# RAW DATA LOADING FOR NEW ML PIPELINES
# ============================================================

def load_raw_data():
    """
    Load raw employee features and binary attrition labels.

    No categorical encoding, scaling, or model artifacts
    are created here. The sklearn model pipeline handles
    imputation, encoding, scaling, and classification.
    """

    df = load_dataset()

    # Validate target labels before converting them.
    if df["Attrition"].isna().any():
        raise ValueError(
            "The Attrition column contains missing values."
        )

    unexpected_labels = (
        set(df["Attrition"].unique()) - {"Yes", "No"}
    )

    if unexpected_labels:
        raise ValueError(
            f"Unexpected Attrition labels: {unexpected_labels}"
        )

    # Remove columns that are not useful for prediction.
    df = df.drop(
        columns=UNNECESSARY_COLUMNS,
        errors="ignore"
    )

    # Separate input features and target.
    X = df.drop(columns=["Attrition"]).copy()

    # Encode target consistently: No = 0, Yes = 1.
    y = df["Attrition"].map({
        "No": 0,
        "Yes": 1
    }).astype(int)

    if X.empty:
        raise ValueError(
            "The dataset contains no employee features."
        )

    if len(X) != len(y):
        raise ValueError(
            "Feature and target row counts do not match."
        )

    return X, y


# ============================================================
# LEGACY PREPROCESSING FOR EXISTING EXPERIMENTS
# ============================================================

def preprocess_data(verbose=True):
    """
    Legacy preprocessing function retained for compatibility
    with existing scripts and experiments.

    IMPORTANT:
    This function one-hot encodes the dataset before splitting.
    Use load_raw_data() with an sklearn Pipeline for the new
    leakage-safe training and prediction workflow.
    """

    df = load_dataset()

    # --------------------------------------------------------
    # 1. Explore the dataset
    # --------------------------------------------------------

    if verbose:
        print("\nFirst 5 Rows:")
        print(df.head())

        print("\nDataset Shape:")
        print(df.shape)

        print("\nDataset Information:")
        df.info()

        print("\nMissing Values:")
        print(df.isnull().sum())

        print("\nStatistical Summary:")
        print(df.describe())

        print("\nColumn Names:")
        print(df.columns.tolist())

        print("\nAttrition Value Counts:")
        print(df["Attrition"].value_counts())

        print("\nAttrition Percentage:")
        print(
            df["Attrition"].value_counts(normalize=True) * 100
        )

        print("\nDuplicate Rows:")
        print(df.duplicated().sum())

        print("\nColumns with only one unique value:")
        for column in df.columns:
            if df[column].nunique() == 1:
                print(column)

    # --------------------------------------------------------
    # 2. Validate and clean target
    # --------------------------------------------------------

    if df["Attrition"].isna().any():
        raise ValueError(
            "The Attrition column contains missing values."
        )

    unexpected_labels = (
        set(df["Attrition"].unique()) - {"Yes", "No"}
    )

    if unexpected_labels:
        raise ValueError(
            f"Unexpected Attrition labels: {unexpected_labels}"
        )

    # --------------------------------------------------------
    # 3. Remove unnecessary columns
    # --------------------------------------------------------

    df = df.drop(
        columns=UNNECESSARY_COLUMNS,
        errors="ignore"
    )

    # --------------------------------------------------------
    # 4. Separate features and target
    # --------------------------------------------------------

    X = df.drop(columns=["Attrition"]).copy()
    y = df["Attrition"].copy()

    if verbose:
        print("\nFeature Matrix Shape:", X.shape)
        print("Target Vector Shape:", y.shape)

    # --------------------------------------------------------
    # 5. Encode target labels
    # --------------------------------------------------------

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y)

    if verbose:
        print("\nEncoded Target Values:")
        print(y[:10])

        print("\nTarget Label Mapping:")
        print(
            dict(
                zip(
                    label_encoder.classes_,
                    label_encoder.transform(
                        label_encoder.classes_
                    )
                )
            )
        )

    # --------------------------------------------------------
    # 6. One-hot encode categorical features
    # --------------------------------------------------------

    X = pd.get_dummies(X, drop_first=True)

    if verbose:
        print("\nFeature Matrix After Encoding:")
        print(X.shape)

    # --------------------------------------------------------
    # 7. Create models directory
    # --------------------------------------------------------

    os.makedirs(MODELS_PATH, exist_ok=True)

    # --------------------------------------------------------
    # 8. Save feature columns for legacy scripts
    # --------------------------------------------------------

    feature_columns_path = os.path.join(
        MODELS_PATH,
        "feature_columns.pkl"
    )

    joblib.dump(
        X.columns.tolist(),
        feature_columns_path
    )

    if verbose:
        print(
            "\nFeature columns saved successfully:",
            feature_columns_path
        )

    # --------------------------------------------------------
    # 9. Split the dataset
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    if verbose:
        print("\nTraining Set:", X_train.shape)
        print("Testing Set:", X_test.shape)

    # --------------------------------------------------------
    # 10. Scale using training data only
    # --------------------------------------------------------

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    if verbose:
        print("\nData Scaling Completed.")

    # --------------------------------------------------------
    # 11. Save scaler for legacy scripts
    # --------------------------------------------------------

    scaler_path = os.path.join(
        MODELS_PATH,
        "scaler.pkl"
    )

    joblib.dump(scaler, scaler_path)

    if verbose:
        print(
            "\nScaler saved successfully:",
            scaler_path
        )

    # --------------------------------------------------------
    # 12. Return results for existing scripts
    # --------------------------------------------------------

    return (
        X_train,
        X_test,
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        scaler,
        label_encoder
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    X, y = load_raw_data()

    print("Raw data loaded successfully.")
    print("Feature shape:", X.shape)
    print("Target shape:", y.shape)
    print("\nAttrition distribution:")
    print(y.value_counts().rename(index={
        0: "No",
        1: "Yes"
    }))

    print("\nRunning legacy preprocessing...")
    preprocess_data()
