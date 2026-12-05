import json
import time

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.config import (
    DATA_DIR,
    ARTIFACTS_DIR,
    RESULTS_DIR,
    PLOTS_DIR,
    FEATURE_COLUMNS,
    CATEGORICAL_FEATURES,
    RANDOM_STATE
)


NUMBER_OF_RECORDS = 1000
WARMUP_RECORDS = 20


def profile_model(name, path, X):

    model = joblib.load(path)

    # Warm up the fitted pipeline.
    for index in range(WARMUP_RECORDS):

        model.predict_proba(
            X.iloc[[index]]
        )

    latencies = []

    start_total = time.perf_counter()

    for index in range(len(X)):

        row = X.iloc[[index]]

        start = time.perf_counter()

        model.predict_proba(row)

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        latencies.append(elapsed)

    sequential_duration = (
        time.perf_counter() - start_total
    )

    # Vectorized batch inference
    batch_start = time.perf_counter()

    model.predict_proba(X)

    batch_duration = (
        time.perf_counter() - batch_start
    )

    return {
        "model": name,
        "records": len(X),
        "artifact_size_kb": (
            path.stat().st_size / 1024
        ),
        "mean_latency_ms": float(
            np.mean(latencies)
        ),
        "p50_latency_ms": float(
            np.percentile(latencies, 50)
        ),
        "p95_latency_ms": float(
            np.percentile(latencies, 95)
        ),
        "p99_latency_ms": float(
            np.percentile(latencies, 99)
        ),
        "sequential_duration_seconds": (
            sequential_duration
        ),
        "sequential_records_per_second": (
            len(X) / sequential_duration
        ),
        "batch_duration_seconds": batch_duration,
        "batch_records_per_second": (
            len(X) / batch_duration
        )
    }


def main():

    df = pd.read_csv(
        DATA_DIR / "test.csv",
        dtype={
            column: str
            for column in CATEGORICAL_FEATURES
        }
    )

    X = df.sample(
        n=NUMBER_OF_RECORDS,
        random_state=RANDOM_STATE
    )[FEATURE_COLUMNS]

    model_paths = {
        "Logistic Regression": (
            ARTIFACTS_DIR / "logistic_regression.joblib"
        ),
        "Random Forest": (
            ARTIFACTS_DIR / "random_forest.joblib"
        )
    }

    results = []

    for name, path in model_paths.items():

        print(f"Profiling {name}...")

        result = profile_model(
            name,
            path,
            X
        )

        results.append(result)

    comparison = pd.DataFrame(results)

    comparison.to_csv(
        RESULTS_DIR / "model_profiling.csv",
        index=False
    )

    with open(
        RESULTS_DIR / "model_profiling.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(results, file, indent=4)

    # Latency comparison
    ax = comparison.set_index("model")[
        [
            "mean_latency_ms",
            "p95_latency_ms",
            "p99_latency_ms"
        ]
    ].plot(
        kind="bar",
        figsize=(9, 5)
    )

    ax.set_title("Model Inference Latency Comparison")
    ax.set_ylabel("Latency (ms)")

    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "17_model_latency_comparison.png",
        dpi=300
    )

    plt.close()

    # Batch throughput comparison
    ax = comparison.set_index("model")[
        [
            "sequential_records_per_second",
            "batch_records_per_second"
        ]
    ].plot(
        kind="bar",
        figsize=(9, 5),
        logy=True
    )

    ax.set_title("Sequential vs Batch Inference Throughput")
    ax.set_ylabel("Records per Second (Log Scale)")

    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "18_batch_throughput_comparison.png",
        dpi=300
    )

    plt.close()

    print("\nMODEL PROFILING RESULTS")

    print(
        comparison.round(4).to_string(index=False)
    )


if __name__ == "__main__":
    main()
