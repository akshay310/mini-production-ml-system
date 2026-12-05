import json
import copy

import pytest

from fastapi.testclient import TestClient

from serving.app import app, predictor

from src.config import (
    BASE_DIR,
    FEATURE_COLUMNS
)


@pytest.fixture(scope="module")
def client():

    with TestClient(app) as test_client:

        yield test_client


@pytest.fixture
def payload():

    path = (
        BASE_DIR
        / "serving"
        / "sample_request.json"
    )

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def test_health_endpoint(client):

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json()["model_loaded"] is True


def test_valid_prediction(client, payload):

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 200

    result = response.json()

    assert 0 <= result["churn_probability"] <= 1

    assert result["predicted_class"] in [0, 1]

    assert result["customerID"] == payload["customerID"]


def test_threshold_consistency(client, payload):

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 200

    result = response.json()

    expected = int(
        result["churn_probability"]
        >= result["threshold"]
    )

    assert result["predicted_class"] == expected


def test_missing_numerical_value(client, payload):

    payload["TotalCharges"] = None

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 200

    assert "TotalCharges" in (
        response.json()["missing_features"]
    )


def test_missing_categorical_value(client, payload):

    payload["Contract"] = None

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 200

    assert "Contract" in (
        response.json()["missing_features"]
    )


def test_unknown_category(client, payload):

    payload["InternetService"] = "Satellite"

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 200

    assert "InternetService" in (
        response.json()["unknown_categories"]
    )


def test_negative_tenure(client, payload):

    payload["tenure"] = -5

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422


def test_negative_charges(client, payload):

    payload["MonthlyCharges"] = -100

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422


def test_invalid_data_type(client, payload):

    payload["MonthlyCharges"] = "invalid"

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422


def test_extreme_outlier(client, payload):

    payload["MonthlyCharges"] = 100000

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422


def test_valid_boundary_values(client, payload):

    payload["tenure"] = 0
    payload["MonthlyCharges"] = 0
    payload["TotalCharges"] = 0

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 200


def test_missing_required_field(client, payload):

    del payload["Contract"]

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422


def test_unexpected_field(client, payload):

    payload["Churn"] = "Yes"

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422


def test_invalid_senior_citizen(client, payload):

    payload["SeniorCitizen"] = 5

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422


def test_empty_customer_id(client, payload):

    payload["customerID"] = ""

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422


def test_all_features_missing(client, payload):

    for column in FEATURE_COLUMNS:

        payload[column] = None

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422


def test_malformed_json(client):

    response = client.post(
        "/predict",
        content="{invalid json",
        headers={
            "Content-Type": "application/json"
        }
    )

    assert response.status_code == 422


def test_empty_payload(client):

    response = client.post(
        "/predict",
        json={}
    )

    assert response.status_code == 422


def test_deterministic_prediction(client, payload):

    first = client.post(
        "/predict",
        json=payload
    )

    second = client.post(
        "/predict",
        json=copy.deepcopy(payload)
    )

    assert first.status_code == 200
    assert second.status_code == 200

    assert first.json()["churn_probability"] == (
        second.json()["churn_probability"]
    )


def test_request_tracing(client, payload):

    first = client.post(
        "/predict",
        json=payload
    )

    second = client.post(
        "/predict",
        json=payload
    )

    assert "X-Request-ID" in first.headers

    assert "X-Process-Time-MS" in first.headers

    assert first.headers["X-Request-ID"] != (
        second.headers["X-Request-ID"]
    )


def test_model_unavailable(
    client,
    payload,
    monkeypatch
):

    monkeypatch.setattr(
        predictor,
        "pipeline",
        None
    )

    health_response = client.get("/health")

    prediction_response = client.post(
        "/predict",
        json=payload
    )

    assert health_response.status_code == 503

    assert prediction_response.status_code == 503


def test_inference_failure(
    client,
    payload,
    monkeypatch
):

    def simulated_failure(*args, **kwargs):

        raise RuntimeError(
            "Simulated model failure"
        )

    monkeypatch.setattr(
        predictor,
        "predict",
        simulated_failure
    )

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 503
