import logging
import time

import joblib
import numpy as np
import pandas as pd

from src.config import (
    MODEL_PATH,
    FEATURE_COLUMNS,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES
)

logger = logging.getLogger(__name__)


class ChurnPredictor:

    def __init__(self, model_path=MODEL_PATH):

        self.model_path = model_path
        self.pipeline = None
        self.threshold = None
        self.model_name = None
        self.model_version = None
        self.known_categories = {}

    @property
    def is_loaded(self):

        return self.pipeline is not None

    def load_model(self):

        if not self.model_path.exists():

            raise FileNotFoundError(
                f"Model artifact not found: "
                f"{self.model_path}"
            )

        artifact = joblib.load(self.model_path)

        if artifact["feature_columns"] != FEATURE_COLUMNS:

            raise ValueError(
                "Model feature schema mismatch"
            )

        pipeline = artifact["pipeline"]

        threshold = float(artifact["threshold"])

        if not 0 <= threshold <= 1:

            raise ValueError(
                "Invalid classification threshold"
            )

        encoder = (
            pipeline
            .named_steps["preprocessor"]
            .named_transformers_["categorical"]
            .named_steps["encoder"]
        )

        known_categories = {
            column: set(map(str, categories))
            for column, categories in zip(
                CATEGORICAL_FEATURES,
                encoder.categories_
            )
        }

        self.threshold = threshold

        self.model_name = artifact["model_name"]

        self.model_version = artifact["model_version"]

        self.known_categories = known_categories

        self.pipeline = pipeline

        logger.info(
            "Model loaded: %s | Version: %s",
            self.model_name,
            self.model_version
        )

    def prepare_input(self, customer_data):

        normalized = {}

        missing_features = []

        unknown_categories = []

        for column in FEATURE_COLUMNS:

            value = customer_data.get(column)

            if value is None:

                normalized[column] = np.nan

                missing_features.append(column)

                continue

            if column in CATEGORICAL_FEATURES:

                value = str(value).strip()

                normalized[column] = value

                if value not in self.known_categories[column]:

                    unknown_categories.append(column)

            elif column in NUMERICAL_FEATURES:

                normalized[column] = float(value)

        if len(missing_features) == len(FEATURE_COLUMNS):

            raise ValueError(
                "At least one predictive feature is required"
            )

        input_df = pd.DataFrame(
            [normalized],
            columns=FEATURE_COLUMNS
        )

        return (
            input_df,
            missing_features,
            unknown_categories
        )

    def predict(self, customer_data):

        if not self.is_loaded:

            raise RuntimeError(
                "Prediction model is unavailable"
            )

        start = time.perf_counter()

        (
            input_df,
            missing_features,
            unknown_categories
        ) = self.prepare_input(customer_data)

        probability = float(
            self.pipeline.predict_proba(
                input_df
            )[0, 1]
        )

        if not np.isfinite(probability):

            raise RuntimeError(
                "Model returned a non-finite score"
            )

        if not 0 <= probability <= 1:

            raise RuntimeError(
                "Model returned an invalid score"
            )

        predicted_class = int(
            probability >= self.threshold
        )

        prediction = (
            "Churn"
            if predicted_class == 1
            else "Retained"
        )

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        return {
            "customerID": customer_data["customerID"],
            "churn_probability": probability,
            "predicted_class": predicted_class,
            "prediction": prediction,
            "threshold": self.threshold,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "inference_latency_ms": round(elapsed_ms, 4),
            "unknown_categories": unknown_categories,
            "missing_features": missing_features
        }
