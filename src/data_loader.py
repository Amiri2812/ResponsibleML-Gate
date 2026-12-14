
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml


# Configuration du dataset
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "adult.csv"

DATASET_ID = 1590
TARGET_COLUMN = "class"
SENSITIVE_COLUMNS = ["sex", "race"]

NUMERICAL_COLUMNS = [
    "age",
    "fnlwgt",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
]

CATEGORICAL_COLUMNS = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "native-country",
]


def download_dataset() -> pd.DataFrame:
    """Télécharge le dataset Adult Income depuis OpenML."""

    print("Downloading Adult Income dataset...")

    dataset = fetch_openml(
        data_id=DATASET_ID,
        as_frame=True,
    )

    df = dataset.frame

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)

    print(f"Dataset saved to: {DATA_PATH}")

    return df


def validate_dataset(df: pd.DataFrame) -> None:
    """Vérifie la structure et la qualité minimale des données."""

    expected_columns = (
        NUMERICAL_COLUMNS
        + CATEGORICAL_COLUMNS
        + SENSITIVE_COLUMNS
        + [TARGET_COLUMN]
    )

    missing_columns = set(expected_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("The dataset is empty.")

    if df[TARGET_COLUMN].isna().any():
        raise ValueError("Missing values in target column.")

    if df["sex"].isna().any():
        raise ValueError("Missing values in sensitive feature.")

    expected_classes = {"<=50K", ">50K"}
    actual_classes = set(df[TARGET_COLUMN].unique())

    if actual_classes != expected_classes:
        raise ValueError(
            f"Unexpected target classes: {actual_classes}"
        )

    print("Dataset validation passed.")


def load_dataset(force_download: bool = False) -> pd.DataFrame:
    """Charge le dataset local ou le télécharge si nécessaire."""

    if force_download or not DATA_PATH.exists():
        download_dataset()
    else:
        print("Loading local dataset...")

    df = pd.read_csv(
        DATA_PATH,
        na_values=["?", " ?"],
    )

    validate_dataset(df)

    return df


def describe_dataset(df: pd.DataFrame) -> None:
    """Affiche les informations essentielles du dataset."""

    print("\n===== DATASET OVERVIEW =====")

    print(f"Number of rows: {df.shape[0]}")
    print(f"Number of columns: {df.shape[1]}")
    print(f"Duplicate rows: {df.duplicated().sum()}")

    print("\n===== FIRST 5 ROWS =====")
    print(df.head())

    print("\n===== DATA TYPES =====")
    print(df.dtypes)

    print("\n===== MISSING VALUES =====")
    print(df.isna().sum())

    print("\n===== TARGET DISTRIBUTION =====")
    print(df[TARGET_COLUMN].value_counts())

    print("\n===== TARGET PERCENTAGES =====")
    print(
        df[TARGET_COLUMN]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print("\n===== SENSITIVE GROUPS =====")
    print(df["sex"].value_counts())

    print("\n===== NUMERICAL FEATURES =====")
    print(NUMERICAL_COLUMNS)

    print("\n===== CATEGORICAL FEATURES =====")
    print(CATEGORICAL_COLUMNS)

    print("\n===== SENSITIVE FEATURES =====")
    print(SENSITIVE_COLUMNS)


if __name__ == "__main__":
    df = load_dataset()
    describe_dataset(df)
