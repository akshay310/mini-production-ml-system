import json
import time
import platform

import requests
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.config import (
    DATA_DIR,
    RESULTS_DIR,
    PLOTS_DIR,
    FEATURE_COLUMNS,
    RANDOM_STATE
)


BASE_URL = "http://127.0.0.1:8000"

NUMBER_OF_REQUESTS = 1000
WARMUP_REQUESTS = 20
REQUEST_TIMEOUT = 30


def prepare_payloads():

    df = pd.read_csv(DATA_DIR / "test.csv")

    df = df.sample(
        n=NUMBER_OF_REQUESTS,
        random_state=RANDOM_STATE
    )

    columns = ["customerID"] + FEATURE_COLUMNS

    payloads = json.loads(
        df[columns].to_json(orient="records")
    )

    return payloads


def summarize_latency(values):

    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        return None

    return {
        "mean_ms": float(np.mean(values)),
        "minimum_ms": float(np.min(values)),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "maximum_ms": float(np.max(values)),
        "std_ms": float(np.std(values))
    }


def generate_plots(df):

    successful = df[df["http_status"] == 200]

    if successful.empty:
        return

    # Client latency distribution
    plt.figure(figsize=(9, 5))

    plt.hist(
        successful["client_latency_ms"],
        bins=40,
        color="#4472C4",
        edgecolor="white"
    )

    for percentile, color in [
        (50, "green"),
        (95, "orange"),
        (99, "red")
    ]:

        value = np.percentile(
            successful["client_latency_ms"],
            percentile
        )

        plt.axvline(
            value,
            color=color,
            linestyle="--",
            label=f"p{percentile}: {value:.2f} ms"
        )

    plt.xlabel("Client Round-trip Latency (ms)")
    plt.ylabel("Request Count")
    plt.title("API Request Latency Distribution")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "14_api_latency_distribution.png",
        dpi=300
    )

    plt.close()

    # Latency over time
    plt.figure(figsize=(11, 5))

    plt.plot(
        successful["request_number"],
        successful["client_latency_ms"],
        linewidth=0.7,
        alpha=0.7,
        label="Individual request latency"
    )

    rolling = (
        successful["client_latency_ms"]
        .rolling(50, min_periods=1)
        .mean()
    )

    plt.plot(
        successful["request_number"],
        rolling,
        color="red",
        linewidth=2,
        label="50-request rolling mean"
    )

    plt.xlabel("Request Number")
    plt.ylabel("Latency (ms)")
    plt.title("API Latency Across Benchmark Requests")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "15_api_latency_over_time.png",
        dpi=300
    )

    plt.close()

    # Compare latency percentiles
    columns = {
        "Client": "client_latency_ms",
        "Server": "server_latency_ms",
        "Inference": "inference_latency_ms"
    }

    comparison = {}

    for name, column in columns.items():

        comparison[name] = [
            np.percentile(successful[column], p)
            for p in [50, 95, 99]
        ]

    comparison_df = pd.DataFrame(
        comparison,
        index=["p50", "p95", "p99"]
    )

    ax = comparison_df.plot(
        kind="bar",
        figsize=(9, 5),
        color=["#4472C4", "#ED7D31", "#529A79"]
    )

    ax.set_title("API Latency Percentile Comparison")
    ax.set_ylabel("Latency (ms)")

    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "16_latency_percentile_comparison.png",
        dpi=300
    )

    plt.close()


def main():

    payloads = prepare_payloads()

    records = []

    print("=" * 65)
    print("CUSTOMER CHURN API PERFORMANCE BENCHMARK")
    print("=" * 65)

    with requests.Session() as session:

        health = session.get(
            f"{BASE_URL}/health",
            timeout=REQUEST_TIMEOUT
        )

        health.raise_for_status()

        health_data = health.json()

        print("Model:", health_data["model_name"])
        print("Version:", health_data["model_version"])

        # Warm-up requests are excluded from metrics.
        print("\nExecuting warm-up requests...")

        for payload in payloads[:WARMUP_REQUESTS]:

            response = session.post(
                f"{BASE_URL}/predict",
                json=payload,
                timeout=REQUEST_TIMEOUT
            )

            response.raise_for_status()

        print("Warm-up completed")

        print(
            f"\nExecuting {NUMBER_OF_REQUESTS} "
            "benchmark requests..."
        )

        benchmark_start = time.perf_counter()

        for index, payload in enumerate(
            payloads,
            start=1
        ):

            start = time.perf_counter()

            record = {
                "request_number": index,
                "customerID": payload["customerID"],
                "http_status": 0,
                "client_latency_ms": None,
                "server_latency_ms": None,
                "inference_latency_ms": None,
                "predicted_class": None,
                "churn_probability": None,
                "request_id": None,
                "error": None
            }

            try:

                response = session.post(
                    f"{BASE_URL}/predict",
                    json=payload,
                    timeout=REQUEST_TIMEOUT
                )

                record["client_latency_ms"] = (
                    time.perf_counter() - start
                ) * 1000

                record["http_status"] = (
                    response.status_code
                )

                record["request_id"] = (
                    response.headers.get("X-Request-ID")
                )

                server_latency = response.headers.get(
                    "X-Process-Time-MS"
                )

                if server_latency is not None:

                    record["server_latency_ms"] = float(
                        server_latency
                    )

                if response.status_code == 200:

                    result = response.json()

                    record["inference_latency_ms"] = (
                        result["inference_latency_ms"]
                    )

                    record["predicted_class"] = (
                        result["predicted_class"]
                    )

                    record["churn_probability"] = (
                        result["churn_probability"]
                    )

                else:

                    record["error"] = (
                        f"HTTP {response.status_code}"
                    )

            except requests.RequestException as error:

                record["client_latency_ms"] = (
                    time.perf_counter() - start
                ) * 1000

                record["error"] = str(error)

            records.append(record)

            if index % 100 == 0:

                print(
                    f"Completed {index}/"
                    f"{NUMBER_OF_REQUESTS} requests"
                )

        elapsed_seconds = (
            time.perf_counter() - benchmark_start
        )

    results_df = pd.DataFrame(records)

    successful = results_df[
        results_df["http_status"] == 200
    ]

    total = len(results_df)

    success_count = len(successful)

    failure_count = total - success_count

    summary = {
        "model_name": health_data["model_name"],
        "model_version": health_data["model_version"],
        "benchmark_environment": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "processor": platform.processor(),
            "concurrency": 1,
            "connection_reuse": True,
            "warmup_requests": WARMUP_REQUESTS
        },
        "total_requests": total,
        "successful_requests": success_count,
        "failed_requests": failure_count,
        "success_rate_percent": (
            success_count / total * 100
        ),
        "error_rate_percent": (
            failure_count / total * 100
        ),
        "total_duration_seconds": elapsed_seconds,
        "throughput_requests_per_second": (
            total / elapsed_seconds
        ),
        "successful_requests_per_second": (
            success_count / elapsed_seconds
        ),
        "client_latency": summarize_latency(
            successful["client_latency_ms"].dropna()
        ),
        "server_latency": summarize_latency(
            successful["server_latency_ms"].dropna()
        ),
        "inference_latency": summarize_latency(
            successful["inference_latency_ms"].dropna()
        )
    }

    results_df.to_csv(
        RESULTS_DIR / "benchmark_results.csv",
        index=False
    )

    with open(
        RESULTS_DIR / "benchmark_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    generate_plots(results_df)

    print("\nBENCHMARK RESULTS")

    print(json.dumps(summary, indent=4))

    print("\nBenchmark completed successfully")


if __name__ == "__main__":
    main()
