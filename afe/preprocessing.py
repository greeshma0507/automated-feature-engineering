import pandas as pd

# ================================
# Load dataset from CSV
# ================================
def load_data(path):
    """
    Loads a CSV file into a pandas DataFrame
    """
    return pd.read_csv(path)


# ================================
# Dataset-specific target preprocessing
# ================================
def preprocess_target(df, dataset_name=None):
    """
    Preprocess target column based on dataset
    """

    # Breast Cancer Wisconsin Dataset
    if dataset_name == "breast_cancer":
        # Convert M (malignant) / B (benign) to 1 / 0
        df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})

    # Wine Quality Dataset
    elif dataset_name == "wine_quality":
        # Convert quality score into binary classification
        # Good wine (>=6) -> 1, Bad wine (<6) -> 0
        df["quality"] = (df["quality"] >= 6).astype(int)

    return df


# ================================
# Split features and target
# + Clean NaN columns
# ================================
def split_features_target(df, target_column):
    """
    Splits DataFrame into features (X) and target (y)
    """

    # Drop ID column if present (dataset-specific safety)
    if "id" in df.columns:
        df = df.drop(columns=["id"])

    # Separate target
    y = df[target_column]

    # Drop target from features
    X = df.drop(columns=[target_column])

    # Drop columns that are completely NaN
    X = X.dropna(axis=1, how="all")

    return X, y
