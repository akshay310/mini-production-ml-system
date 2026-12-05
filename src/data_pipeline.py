import logging
import json

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from src.config import (
    DATA_PATH,
    DATA_DIR,
    RESULTS_DIR,
    RANDOM_STATE,
    TARGET_COLUMN,
    ID_COLUMN,
    FEATURE_COLUMNS,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    TRAIN_SIZE,
    VALIDATION_SIZE,
    TEST_SIZE
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


def load_data():
    """Load the raw customer churn dataset."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    logger.info("Dataset loaded successfully")
    logger.info("Dataset shape: %s", df.shape)

    return df


def validate_data(df):
    """Validate required columns, IDs and target values."""

    required_columns = (
        FEATURE_COLUMNS + [ID_COLUMN, TARGET_COLUMN]
    )

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df[ID_COLUMN].isna().any():
        raise ValueError("Missing customer IDs detected")

    if df[ID_COLUMN].duplicated().any():
        raise ValueError("Duplicate customer IDs detected")

    valid_targets = {"Yes", "No"}

    if not df[TARGET_COLUMN].isin(valid_targets).all():
        raise ValueError("Invalid target values detected")

    logger.info("Data validation completed successfully")


def clean_data(df):
    """Apply deterministic cleaning without fitted statistics."""

    df = df.copy()

    for column in NUMERICAL_FEATURES:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    for column in CATEGORICAL_FEATURES:
        df[column] = df[column].apply(
            lambda value: str(value).strip()
            if pd.notna(value)
            else float("nan")
        )

        df[column] = df[column].replace(
            "", float("nan")
        )

    df[TARGET_COLUMN] = df[TARGET_COLUMN].map({
        "Yes": 1,
        "No": 0
    })

    logger.info("Data cleaning completed")
    logger.info(
        "Total missing values: %d",
        df.isna().sum().sum()
    )

    return df


def split_data(df):
    """Create stratified train, validation and test sets."""

    train_df, temporary_df = train_test_split(
        df,
        train_size=TRAIN_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[TARGET_COLUMN]
    )

    validation_df, test_df = train_test_split(
        temporary_df,
        test_size=TEST_SIZE / (
            VALIDATION_SIZE + TEST_SIZE
        ),
        random_state=RANDOM_STATE,
        stratify=temporary_df[TARGET_COLUMN]
    )

    logger.info("Training records: %d", len(train_df))
    logger.info("Validation records: %d", len(validation_df))
    logger.info("Testing records: %d", len(test_df))

    return train_df, validation_df, test_df


def validate_partitions(train_df, validation_df, test_df):
    """Ensure that customer IDs do not overlap."""

    train_ids = set(train_df[ID_COLUMN])
    validation_ids = set(validation_df[ID_COLUMN])
    test_ids = set(test_df[ID_COLUMN])

    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)

    logger.info("No customer overlap across partitions")


def build_preprocessor():
    """Construct an unfitted preprocessing pipeline."""

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                NUMERICAL_FEATURES
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES
            )
        ],
        remainder="drop"
    )

    return preprocessor


def generate_data_summary(df, partitions):
    """Generate data quality and partition statistics."""

    summary = {
        "total_records": int(len(df)),
        "total_columns": int(df.shape[1]),
        "feature_count": len(FEATURE_COLUMNS),
        "missing_values": {
            column: int(count)
            for column, count in
            df.isna().sum().items()
        },
        "class_distribution": {
            str(label): int(count)
            for label, count in
            df[TARGET_COLUMN].value_counts().items()
        },
        "partitions": {}
    }

    for name, partition in partitions.items():

        summary["partitions"][name] = {
            "records": int(len(partition)),
            "churned": int(
                partition[TARGET_COLUMN].sum()
            ),
            "retained": int(
                (partition[TARGET_COLUMN] == 0).sum()
            ),
            "churn_rate": float(
                partition[TARGET_COLUMN].mean()
            )
        }

    output_path = RESULTS_DIR / "data_summary.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    logger.info("Data summary saved: %s", output_path)

    return summary


def main():

    df = load_data()

    validate_data(df)

    df = clean_data(df)

    train_df, validation_df, test_df = split_data(df)

    validate_partitions(
        train_df,
        validation_df,
        test_df
    )

    partitions = {
        "train": train_df,
        "validation": validation_df,
        "test": test_df
    }

    for name, partition in partitions.items():

        output_path = DATA_DIR / f"{name}.csv"

        partition.to_csv(
            output_path,
            index=False
        )

        logger.info("Partition saved: %s", output_path)

    summary = generate_data_summary(
        df,
        partitions
    )

    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()
