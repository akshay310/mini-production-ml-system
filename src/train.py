import json
import logging
import time
import hashlib
import platform

from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold
)

from src.config import (
    DATA_DIR,
    DATA_PATH,
    ARTIFACTS_DIR,
    RESULTS_DIR,
    FEATURE_COLUMNS,
    CATEGORICAL_FEATURES,
    TARGET_COLUMN,
    RANDOM_STATE,
    MODEL_PATH,
    METADATA_PATH,
    MINIMUM_PRECISION
)

from src.data_pipeline import build_preprocessor

from src.evaluate import (
    calculate_metrics,
    optimize_threshold,
    plot_confusion_matrix,
    plot_precision_recall_curves,
    plot_roc_curves,
    plot_threshold_analysis,
    plot_model_comparison
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


def load_partition(name):

    path = DATA_DIR / f"{name}.csv"

    if not path.exists():

        raise FileNotFoundError(
            f"{path} not found. "
            "Run python -m src.data_pipeline first."
        )

    df = pd.read_csv(
        path,
        dtype={
            column: str
            for column in CATEGORICAL_FEATURES
        }
    )

    X = df[FEATURE_COLUMNS].copy()

    y = df[TARGET_COLUMN].astype(int)

    return X, y


def create_pipeline(model):

    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", model)
        ]
    )


def train_dummy_model(X_train, y_train):

    logger.info("Training Dummy Classifier")

    pipeline = create_pipeline(
        DummyClassifier(
            strategy="most_frequent",
            random_state=RANDOM_STATE
        )
    )

    start = time.perf_counter()

    pipeline.fit(X_train, y_train)

    elapsed = time.perf_counter() - start

    return pipeline, {
        "training_time_seconds": elapsed,
        "best_parameters": {},
        "best_cv_average_precision": None
    }


def train_logistic_regression(X_train, y_train):

    logger.info("Training Logistic Regression")

    pipeline = create_pipeline(
        LogisticRegression(
            class_weight="balanced",
            solver="liblinear",
            max_iter=2000,
            random_state=RANDOM_STATE
        )
    )

    parameter_grid = {
        "classifier__C": [
            0.01,
            0.1,
            1.0,
            10.0
        ],
        "classifier__penalty": [
            "l1",
            "l2"
        ]
    }

    return tune_model(
        pipeline,
        parameter_grid,
        X_train,
        y_train
    )


def train_random_forest(X_train, y_train):

    logger.info("Training Random Forest")

    pipeline = create_pipeline(
        RandomForestClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=1
        )
    )

    parameter_grid = {
        "classifier__n_estimators": [
            100,
            200
        ],
        "classifier__max_depth": [
            5,
            10,
            None
        ],
        "classifier__min_samples_leaf": [
            2,
            5
        ]
    }

    return tune_model(
        pipeline,
        parameter_grid,
        X_train,
        y_train
    )


def tune_model(
    pipeline,
    parameter_grid,
    X_train,
    y_train
):

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grid,
        scoring="average_precision",
        cv=cv,
        n_jobs=1,
        verbose=1,
        refit=True,
        error_score="raise",
        return_train_score=True
    )

    start = time.perf_counter()

    search.fit(X_train, y_train)

    elapsed = time.perf_counter() - start

    logger.info(
        "Best parameters: %s",
        search.best_params_
    )

    logger.info(
        "Best CV Average Precision: %.4f",
        search.best_score_
    )

    model_name = (
        pipeline.named_steps["classifier"]
        .__class__.__name__
    )

    pd.DataFrame(search.cv_results_).to_csv(
        RESULTS_DIR / f"{model_name}_cv_results.csv",
        index=False
    )

    return search.best_estimator_, {
        "training_time_seconds": float(elapsed),
        "best_parameters": search.best_params_,
        "best_cv_average_precision": float(
            search.best_score_
        )
    }


def save_json(data, path):

    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False
        )


def main():

    logger.info("Starting model training")

    # Load training and validation partitions only.
    X_train, y_train = load_partition("train")
    X_val, y_val = load_partition("validation")

    logger.info("Training shape: %s", X_train.shape)
    logger.info("Validation shape: %s", X_val.shape)

    # Train candidate models.
    training_functions = {
        "Dummy Classifier": train_dummy_model,
        "Logistic Regression": train_logistic_regression,
        "Random Forest": train_random_forest
    }

    models = {}
    training_details = {}
    validation_results = {}
    validation_probabilities = {}

    for model_name, train_function in (
        training_functions.items()
    ):

        model, details = train_function(
            X_train,
            y_train
        )

        models[model_name] = model
        training_details[model_name] = details

        probabilities = model.predict_proba(
            X_val
        )[:, 1]

        validation_probabilities[
            model_name
        ] = probabilities

        metrics = calculate_metrics(
            y_val,
            probabilities,
            threshold=0.5
        )

        validation_results[model_name] = metrics

        logger.info(
            "%s validation AP: %.4f",
            model_name,
            metrics["average_precision"]
        )

    # Select production candidate using validation AP.
    selected_model_name = max(
        ["Logistic Regression", "Random Forest"],
        key=lambda name: validation_results[name][
            "average_precision"
        ]
    )

    selected_model = models[selected_model_name]

    logger.info(
        "Selected production model: %s",
        selected_model_name
    )

    # Optimize the classification threshold
    # using validation data only.
    threshold_details, threshold_results = (
        optimize_threshold(
            y_val,
            validation_probabilities[
                selected_model_name
            ],
            minimum_precision=MINIMUM_PRECISION
        )
    )

    selected_threshold = threshold_details["threshold"]

    logger.info(
        "Selected threshold: %.4f",
        selected_threshold
    )

    logger.info(
        "Threshold selection strategy: %s",
        threshold_details["strategy"]
    )

    threshold_results.to_csv(
        RESULTS_DIR / "threshold_analysis.csv",
        index=False
    )

    plot_threshold_analysis(
        threshold_results,
        selected_threshold
    )

    # Freeze the model and threshold before test evaluation.
    model_version = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%SZ")

    artifact = {
        "pipeline": selected_model,
        "threshold": selected_threshold,
        "model_name": selected_model_name,
        "model_version": model_version,
        "feature_columns": FEATURE_COLUMNS
    }

    joblib.dump(
        artifact,
        MODEL_PATH,
        compress=3
    )

    metadata = {
        "model_name": selected_model_name,
        "model_version": model_version,
        "training_timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "threshold": selected_threshold,
        "threshold_selection": threshold_details,
        "training_records": len(X_train),
        "validation_records": len(X_val),
        "feature_count": len(FEATURE_COLUMNS),
        "feature_columns": FEATURE_COLUMNS,
        "training_churn_rate": float(y_train.mean()),
        "random_state": RANDOM_STATE,
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "dataset_sha256": hashlib.sha256(
            DATA_PATH.read_bytes()
        ).hexdigest(),
        "model_sha256": hashlib.sha256(
            MODEL_PATH.read_bytes()
        ).hexdigest(),
        "training_details": training_details[
            selected_model_name
        ]
    }

    save_json(metadata, METADATA_PATH)

    logger.info("Production artifact saved: %s", MODEL_PATH)

    # Serialize candidate models for reproducibility.
    for model_name, model in models.items():

        filename = (
            model_name.lower()
            .replace(" ", "_")
        )

        joblib.dump(
            model,
            ARTIFACTS_DIR / f"{filename}.joblib",
            compress=3
        )

    # Only now load the independent test partition.
    X_test, y_test = load_partition("test")

    logger.info("Test shape: %s", X_test.shape)

    test_results = {}
    test_probabilities = {}

    for model_name, model in models.items():

        probabilities = model.predict_proba(
            X_test
        )[:, 1]

        test_probabilities[model_name] = probabilities

        test_results[model_name] = calculate_metrics(
            y_test,
            probabilities,
            threshold=0.5
        )

    selected_test_probabilities = test_probabilities[
        selected_model_name
    ]

    optimized_test_metrics = calculate_metrics(
        y_test,
        selected_test_probabilities,
        selected_threshold
    )

    optimized_validation_metrics = calculate_metrics(
        y_val,
        validation_probabilities[selected_model_name],
        selected_threshold
    )

    # Save all empirical evaluation results.
    evaluation_results = {
        "training_details": training_details,
        "validation_results": validation_results,
        "test_results_default_threshold": test_results,
        "selected_model": selected_model_name,
        "threshold_selection": threshold_details,
        "selected_model_validation_optimized": (
            optimized_validation_metrics
        ),
        "selected_model_test_optimized": (
            optimized_test_metrics
        )
    }

    save_json(
        evaluation_results,
        RESULTS_DIR / "evaluation_metrics.json"
    )

    pd.DataFrame(validation_results).T.to_csv(
        RESULTS_DIR / "validation_model_comparison.csv"
    )

    pd.DataFrame(test_results).T.to_csv(
        RESULTS_DIR / "test_model_comparison.csv"
    )

    threshold_comparison = pd.DataFrame({
        "Default Threshold": test_results[
            selected_model_name
        ],
        "Optimized Threshold": optimized_test_metrics
    }).T

    threshold_comparison.to_csv(
        RESULTS_DIR / "threshold_comparison.csv"
    )

    # Generate evaluation plots.
    plot_precision_recall_curves(
        y_test,
        test_probabilities
    )

    plot_roc_curves(
        y_test,
        test_probabilities
    )

    plot_model_comparison(test_results)

    plot_confusion_matrix(
        y_test,
        selected_test_probabilities,
        0.5,
        selected_model_name,
        "12_confusion_matrix_default.png"
    )

    plot_confusion_matrix(
        y_test,
        selected_test_probabilities,
        selected_threshold,
        selected_model_name,
        "13_confusion_matrix_optimized.png"
    )

    # Verify that serialization preserves predictions.
    loaded_artifact = joblib.load(MODEL_PATH)

    reloaded_probabilities = (
        loaded_artifact["pipeline"]
        .predict_proba(X_test)[:, 1]
    )

    np.testing.assert_allclose(
        selected_test_probabilities,
        reloaded_probabilities,
        rtol=1e-10,
        atol=1e-12
    )

    logger.info(
        "Serialized model prediction integrity verified"
    )

    print("\n" + "=" * 75)
    print("VALIDATION MODEL COMPARISON")
    print("=" * 75)

    print(
        pd.DataFrame(validation_results)
        .T[
            [
                "accuracy",
                "precision",
                "recall",
                "macro_f1",
                "average_precision",
                "roc_auc"
            ]
        ]
        .round(4)
        .to_string()
    )

    print("\n" + "=" * 75)
    print("TEST MODEL COMPARISON")
    print("=" * 75)

    print(
        pd.DataFrame(test_results)
        .T[
            [
                "accuracy",
                "precision",
                "recall",
                "macro_f1",
                "average_precision",
                "roc_auc"
            ]
        ]
        .round(4)
        .to_string()
    )

    print("\nSelected Model:", selected_model_name)
    print("Selected Threshold:", selected_threshold)

    print("\nTHRESHOLD COMPARISON")

    print(
        threshold_comparison[
            [
                "threshold",
                "accuracy",
                "precision",
                "recall",
                "macro_f1",
                "false_positives",
                "false_negatives"
            ]
        ].round(4).to_string()
    )

    logger.info("Model training completed successfully")


if __name__ == "__main__":
    main()
