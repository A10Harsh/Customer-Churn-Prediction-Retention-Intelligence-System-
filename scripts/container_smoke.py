"""Synthetic-only read/write smoke checks for an isolated Compose database."""

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from uuid import uuid4

BASE = os.getenv("API_BASE", "http://127.0.0.1:8000")
DASHBOARD = os.getenv("DASHBOARD_BASE", "http://127.0.0.1:8501")
KEY = os.getenv("COMPOSE_API_KEY") or os.getenv("API_KEY")


def request(path: str, *, method: str = "GET", payload=None, authenticated=True):
    headers = {"Accept": "application/json"}
    if authenticated and KEY:
        headers["X-API-Key"] = KEY
    if payload is not None:
        headers["Content-Type"] = "application/json"
    body = json.dumps(payload).encode() if payload is not None else None
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(
            urllib.request.Request(
                BASE + path, data=body, headers=headers, method=method
            ),
            timeout=20,
        ) as response:
            result = json.load(response)
            status = response.status
    except urllib.error.HTTPError as exc:
        result = json.load(exc)
        status = exc.code
    return status, result, round((time.perf_counter() - started) * 1000, 1)


def customer(identifier: str, tenure: int):
    return {
        "external_id": identifier,
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": tenure,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "One year",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 55.5,
        "TotalCharges": 55.5 * tenure,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bulk-customers", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.bulk_customers <= 10000:
        parser.error("--bulk-customers must be between 0 and 10000")
    if not KEY:
        raise SystemExit("COMPOSE_API_KEY or API_KEY is required")
    status, ready, _ = request("/health/ready", authenticated=False)
    assert status == 200 and ready["status"] == "ready"
    with urllib.request.urlopen(DASHBOARD, timeout=10) as response:
        assert response.status == 200
    status, _, _ = request("/api/v1/model/info", authenticated=False)
    assert status == 401
    status, _, _ = request("/api/v1/predictions", method="POST", payload={})
    assert status == 422
    identifier = "COMPOSE-SYNTHETIC-" + uuid4().hex[:12]
    status, _, _ = request(
        "/api/v1/customers", method="POST", payload=customer(identifier, 12)
    )
    assert status == 201
    status, prediction, latency_ms = request(
        "/api/v1/predictions", method="POST", payload={"customer_id": identifier}
    )
    assert status == 201 and prediction["prediction_id"]
    prediction_id = prediction["prediction_id"]
    status, _, _ = request(
        f"/api/v1/predictions/{prediction_id}/explanation", method="POST"
    )
    assert status in (200, 201)
    status, _, _ = request(f"/api/v1/predictions/{prediction_id}/explanation")
    assert status == 200
    batch = [
        {"customer": customer("COMPOSE-BATCH-" + uuid4().hex[:12], tenure)}
        for tenure in (3, 24)
    ]
    status, result, _ = request(
        "/api/v1/predictions/batch", method="POST", payload={"customers": batch}
    )
    assert status == 201 and len(result["predictions"]) == 2
    for start in range(0, args.bulk_customers, 100):
        subjects = [
            {"customer": customer("COMPOSE-BULK-" + uuid4().hex[:12], 1 + i % 72)}
            for i in range(start, min(start + 100, args.bulk_customers))
        ]
        status, result, _ = request(
            "/api/v1/predictions/batch",
            method="POST",
            payload={"customers": subjects},
        )
        assert status == 201 and result["count"] == len(subjects)
    status, monitoring, _ = request("/api/v1/monitoring/status")
    assert status == 200 and "state" in monitoring
    if os.getenv("EXPECT_MONITORING_REPORT") == "1":
        status, latest, _ = request("/api/v1/monitoring/latest")
        assert status == 200 and latest["available"]
        if os.getenv("EXPECTED_MONITORED_CUSTOMERS"):
            report = latest["report"]
            assert report["current"]["unique_customers"] == int(
                os.environ["EXPECTED_MONITORED_CUSTOMERS"]
            )
            assert report["feature_drift"]["eligible_features"] == 19
    print(
        json.dumps(
            {
                "api_ready": True,
                "dashboard_http": 200,
                "authentication_rejected": True,
                "prediction_id_created": True,
                "batch_predictions": 2,
                "shap_retrieved": True,
                "monitoring_state": monitoring["state"],
                "single_prediction_latency_ms": latency_ms,
            }
        )
    )


if __name__ == "__main__":
    main()
