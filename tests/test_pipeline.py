import joblib
import numpy as np
import pandas as pd

from src.config import (
    DATA_DIR,
    MODEL_PATH,
    FEATURE_COLUMNS,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES
)

from src.data_pipeline import build_preprocessor


def load_partition(name):

    return pd.read_csv(
        DATA_DIR / f"{name}.csv",
        dtype={
            column: str
            for column in CATEGORICAL_FEATURES
        }
    )


def test_partition_sizes():

    train = load_partition("train")
    validation = load_partition("validation")
    test = load_partition("test")

    assert len(train) == 4930

    assert len(validation) == 1056

    assert len(test) == 1057


def test_no_customer_overlap():

    train = load_partition("train")
    validation = load_partition("validation")
    test = load_partition("test")

    train_ids = set(train["customerID"])
    validation_ids = set(validation["customerID"])
    test_ids = set(test["customerID"])

    assert train_ids.isdisjoint(validation_ids)

    assert train_ids.isdisjoint(test_ids)

    assert validation_ids.isdisjoint(test_ids)


def test_stratified_distribution():

    partitions = [
        load_partition("train"),
        load_partition("validation"),
        load_partition("test")
    ]

    churn_rates = [
        df["Churn"].mean()
        for df in partitions
    ]

    assert max(churn_rates) - min(churn_rates) < 0.01


def test_feature_exclusion():

    assert "customerID" not in FEATURE_COLUMNS

    assert "Churn" not in FEATURE_COLUMNS

    assert len(FEATURE_COLUMNS) == 19


def test_preprocessor_missing_values():

    train = load_partition("train")

    X = train[FEATURE_COLUMNS].copy()

    preprocessor = build_preprocessor()

    transformed = preprocessor.fit_transform(X)

    assert np.isfinite(transformed).all()


def test_preprocessor_unseen_categories():

    train = load_partition("train")

    X = train[FEATURE_COLUMNS].copy()

    preprocessor = build_preprocessor()

    preprocessor.fit(X)

    sample = X.iloc[[0]].copy()

    sample["InternetService"] = "Satellite"

    transformed = preprocessor.transform(sample)

    assert np.isfinite(transformed).all()


def test_training_only_imputation():

    train = load_partition("train")

    X = train[FEATURE_COLUMNS]

    artifact = joblib.load(MODEL_PATH)

    imputer = (
        artifact["pipeline"]
        .named_steps["preprocessor"]
        .named_transformers_["numerical"]
        .named_steps["imputer"]
    )

    expected_medians = (
        X[NUMERICAL_FEATURES]
        .median()
        .to_numpy()
    )

    np.testing.assert_allclose(
        imputer.statistics_,
        expected_medians
    )


def test_serialized_model():

    artifact = joblib.load(MODEL_PATH)

    assert "pipeline" in artifact

    assert "threshold" in artifact

    assert 0 <= artifact["threshold"] <= 1

    assert artifact["feature_columns"] == FEATURE_COLUMNS


def test_prediction_range():

    test = load_partition("test")

    X = test[FEATURE_COLUMNS].head(20)

    artifact = joblib.load(MODEL_PATH)

    probabilities = (
        artifact["pipeline"]
        .predict_proba(X)[:, 1]
    )

    assert np.isfinite(probabilities).all()

    assert (probabilities >= 0).all()

    assert (probabilities <= 1).all()
