import json
import time

import requests

from src.config import BASE_DIR, RESULTS_DIR


BASE_URL = "http://127.0.0.1:8000"

SAMPLE_PATH = (
    BASE_DIR
    / "serving"
    / "sample_request.json"
)


def main():

    print("=" * 65)
    print("CUSTOMER CHURN API INTEGRATION TEST")
    print("=" * 65)

    health_response = requests.get(
        f"{BASE_URL}/health",
        timeout=10
    )

    health_response.raise_for_status()

    print("\nHEALTH CHECK")

    print(
        json.dumps(
            health_response.json(),
            indent=4
        )
    )

    with open(
        SAMPLE_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        payload = json.load(file)

    start = time.perf_counter()

    response = requests.post(
        f"{BASE_URL}/predict",
        json=payload,
        timeout=30
    )

    round_trip_latency = (
        time.perf_counter() - start
    ) * 1000

    print("\nPREDICTION RESPONSE")

    print("HTTP Status:", response.status_code)

    response.raise_for_status()

    result = response.json()

    print(json.dumps(result, indent=4))

    print("\nPERFORMANCE INFORMATION")

    print(
        "Client round-trip latency:",
        round(round_trip_latency, 4),
        "ms"
    )

    print(
        "Server processing latency:",
        response.headers.get(
            "X-Process-Time-MS"
        ),
        "ms"
    )

    print(
        "Model inference latency:",
        result["inference_latency_ms"],
        "ms"
    )

    print(
        "Request ID:",
        response.headers.get(
            "X-Request-ID"
        )
    )

    evidence = {
        "health_check": health_response.json(),
        "request": payload,
        "prediction_response": result,
        "http_status": response.status_code,
        "client_latency_ms": round_trip_latency,
        "server_latency_ms": float(
            response.headers["X-Process-Time-MS"]
        ),
        "request_id": response.headers.get(
            "X-Request-ID"
        )
    }

    output_path = (
        RESULTS_DIR
        / "api_sample_response.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            evidence,
            file,
            indent=4
        )

    print("\nEvidence saved:", output_path)

    print("\nAPI integration test completed successfully")


if __name__ == "__main__":
    main()
