"""API contracts against isolated PostgreSQL and static recommendation output."""

from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from retention.api.app import create_app
from retention.api.config import APISettings
from retention.database.connection import session_scope
from retention.database.inference import frozen_predictor
from retention.database.models import (
    Explanation,
    Prediction,
    RecommendationRecord,
)
from retention.database.repository import get_customer, get_prediction
from retention.explainability.service import frozen_explanation_service
from retention.genai.schemas import (
    ActionID,
    Channel,
    LLMSelection,
    Priority,
    ReasonCode,
    Recommendation,
)
from retention.genai.service import recommend_prediction


def synthetic_customer(external_id: str) -> dict:
    return {
        "external_id": external_id,
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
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
        "TotalCharges": 666.0,
    }


def static_fallback(factory, prediction_id, *, regenerate_fallback=False):
    with session_scope(factory) as session:
        prediction = session.get(Prediction, prediction_id)
        assert prediction is not None
        explanation_id = session.scalar(
            select(Explanation.id)
            .where(Explanation.prediction_id == prediction.id)
            .limit(1)
        )
        assert explanation_id is not None
    return type(
        "StaticFallbackResult",
        (),
        {
            "id": str(uuid4()),
            "prediction_id": str(prediction_id),
            "explanation_id": str(explanation_id),
            "generation_source": "fallback",
            "provider": "google",
            "model": "configured-model",
            "prompt_version": "3",
            "policy_version": "1",
            "created_at": None,
            "recommendation": Recommendation(
                action_id=ActionID.HUMAN_REVIEW,
                priority=Priority.high,
                channel=Channel.internal,
                summary="Route this account for human review.",
                rationale="Use analyst review for this synthetic test fixture.",
                evidence_refs=["prediction:risk"],
                talking_points=[],
                human_approval_required=True,
                limitations="Static test fixture; no generation was performed.",
                reason_codes=[ReasonCode.INSUFFICIENT_EVIDENCE],
                rendering_version="3",
            ),
            "regenerate_fallback": regenerate_fallback,
        },
    )()


@pytest.fixture
def api_runtime(database, monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    engine = database.kw["bind"]
    calls = []

    def recommendation_stub(factory, prediction_id, *, regenerate_fallback=False):
        calls.append((prediction_id, regenerate_fallback))
        return static_fallback(
            factory,
            prediction_id,
            regenerate_fallback=regenerate_fallback,
        )

    settings = APISettings(
        environment="test",
        max_batch_size=2,
        max_request_bytes=1024,
        allowed_origins=("http://localhost:8501",),
    )
    application = create_app(
        settings,
        engine=engine,
        session_factory=database,
        predictor=frozen_predictor(),
        explanation_service=frozen_explanation_service(),
        recommendation_runner=recommendation_stub,
    )
    return application, database, calls


@pytest.fixture
def api_client(api_runtime):
    application, _, _ = api_runtime
    with TestClient(application, raise_server_exceptions=False) as client:
        yield client


def test_health_docs_and_request_correlation(api_client, monkeypatch):
    import retention.api.middleware as middleware

    messages = []
    monkeypatch.setattr(
        middleware.logger,
        "info",
        lambda template, *args: messages.append(template % args),
    )
    live = api_client.get("/health/live", headers={"X-Request-ID": "api-test.1"})
    assert live.status_code == 200
    assert live.json() == {"status": "alive"}
    assert live.headers["X-Request-ID"] == "api-test.1"
    assert any("request_id=api-test.1" in message for message in messages)
    assert any(
        "duration_ms=" in message and "status=200" in message for message in messages
    )

    ready = api_client.get("/health/ready")
    assert ready.status_code == 200
    assert ready.json()["dependencies"]["model"] == "available"
    assert ready.json()["dependencies"]["database"] == "available"
    assert ready.json()["dependencies"]["genai"] == {
        "optional": True,
        "configured": False,
    }
    assert api_client.get("/docs").status_code == 200
    assert api_client.get("/redoc").status_code == 200
    spec = api_client.get("/openapi.json").json()
    assert "/api/v1/predictions/{prediction_id}/explanation" in spec["paths"]
    assert "x-api-key" in str(spec["paths"]["/api/v1/customers"]["post"]).lower()
    not_found = api_client.get("/not-a-route")
    assert not_found.status_code == 404
    assert not_found.json()["error_code"] == "NOT_FOUND"


def test_default_lifespan_loads_and_releases_process_resources(database, monkeypatch):
    import os

    monkeypatch.setenv("DATABASE_URL", os.environ["TEST_DATABASE_URL"])
    application = create_app(
        APISettings(environment="test", allowed_origins=("http://localhost",))
    )
    with TestClient(application) as client:
        assert client.get("/health/ready").status_code == 200
        assert application.state.session_factory is not None
        assert application.state.predictor.threshold == pytest.approx(
            0.3304499866713542
        )
    assert application.state.engine.pool.checkedout() == 0


def test_authentication_fails_closed_outside_development(api_runtime):
    application, database, _ = api_runtime
    secret = "s" * 40
    settings = APISettings(
        environment="production",
        api_key=secret,
        allowed_origins=("https://dashboard.example.test",),
    )
    protected = create_app(
        settings,
        engine=database.kw["bind"],
        session_factory=database,
        predictor=frozen_predictor(),
        explanation_service=frozen_explanation_service(),
    )
    with TestClient(protected) as client:
        denied = client.get("/api/v1/model/info")
        assert denied.status_code == 401
        assert denied.json()["error_code"] == "UNAUTHORIZED"
        assert denied.json()["request_id"] == denied.headers["X-Request-ID"]
        wrong_key = client.get("/api/v1/model/info", headers={"X-API-Key": "x" * 40})
        assert wrong_key.status_code == 401
        allowed = client.get("/api/v1/model/info", headers={"X-API-Key": secret})
        assert allowed.status_code == 200
        model = allowed.json()
        assert model["model_name"] == "customer-churn-predictor"
        assert model["threshold"] == pytest.approx(0.3304499866713542)
        assert "artifact_path" not in model
        assert "model_path" not in model
        assert "average_precision" in model["evaluation_metrics"]
        assert "GOOGLE_API_KEY" not in str(model)
    assert application.state.settings.environment == "test"


def test_customer_crud_and_merged_validation(api_client, api_runtime):
    _, factory, _ = api_runtime
    customer = synthetic_customer(f"API-CRUD-{uuid4().hex}")
    created = api_client.post("/api/v1/customers", json=customer)
    assert created.status_code == 201, created.json()
    assert created.json()["external_id"] == customer["external_id"]
    duplicate = api_client.post("/api/v1/customers", json=customer)
    assert duplicate.status_code == 409
    unknown_field = api_client.post(
        "/api/v1/customers", json={**customer, "untrusted": "field"}
    )
    assert unknown_field.status_code == 422

    fetched = api_client.get(f"/api/v1/customers/{customer['external_id']}")
    assert fetched.status_code == 200
    invalid = api_client.patch(
        f"/api/v1/customers/{customer['external_id']}",
        json={"PhoneService": "No"},
    )
    assert invalid.status_code == 422
    assert invalid.json()["error_code"] == "INVALID_CUSTOMER"

    updated = api_client.patch(
        f"/api/v1/customers/{customer['external_id']}", json={"tenure": 13}
    )
    assert updated.status_code == 200
    assert updated.json()["tenure"] == 13
    listed = api_client.get("/api/v1/customers", params={"limit": 1})
    assert listed.status_code == 200
    assert len(listed.json()) == 1
    over_limit = api_client.get("/api/v1/customers", params={"limit": 101})
    assert over_limit.status_code == 422
    missing = api_client.get("/api/v1/customers/unknown-customer")
    assert missing.status_code == 404
    with session_scope(factory) as session:
        stored = get_customer(session, customer["external_id"])
        assert stored.tenure == 13


def test_single_batch_history_and_immutable_prediction_snapshot(
    api_client, api_runtime
):
    _, factory, _ = api_runtime
    first = synthetic_customer(f"API-PRED-{uuid4().hex}")
    second = synthetic_customer(f"API-BATCH-{uuid4().hex}")
    assert api_client.post("/api/v1/customers", json=first).status_code == 201
    single = api_client.post(
        "/api/v1/predictions",
        json={"customer_id": first["external_id"]},
    )
    assert single.status_code == 201
    single_result = single.json()
    assert 0 <= single_result["churn_probability"] <= 1
    assert single_result["threshold"] == pytest.approx(0.3304499866713542)
    assert single_result["model_version"] == "1"
    threshold_override = api_client.post(
        "/api/v1/predictions",
        json={"customer_id": first["external_id"], "threshold": 0.9},
    )
    assert threshold_override.status_code == 422
    supplied_customer = synthetic_customer(f"API-SINGLE-{uuid4().hex}")
    supplied = api_client.post(
        "/api/v1/predictions", json={"customer": supplied_customer}
    )
    assert supplied.status_code == 201
    assert supplied.json()["customer_id"] == supplied_customer["external_id"]

    batch = api_client.post(
        "/api/v1/predictions/batch",
        json={
            "customers": [
                {"customer_id": first["external_id"]},
                {"customer": second},
            ]
        },
    )
    assert batch.status_code == 201
    assert batch.json()["count"] == 2
    batch_first = batch.json()["predictions"][0]
    assert batch_first["churn_probability"] == pytest.approx(
        single_result["churn_probability"], abs=1e-12
    )
    assert batch_first["predicted_churn"] == single_result["predicted_churn"]
    assert batch_first["prediction_id"] != single_result["prediction_id"]

    updated = api_client.patch(
        f"/api/v1/customers/{first['external_id']}", json={"tenure": 20}
    )
    assert updated.status_code == 200
    history = api_client.get(f"/api/v1/customers/{first['external_id']}/predictions")
    assert history.status_code == 200
    assert len(history.json()) == 2
    stored = api_client.get(f"/api/v1/predictions/{single_result['prediction_id']}")
    assert stored.status_code == 200
    with session_scope(factory) as session:
        prediction = get_prediction(session, single_result["prediction_id"])
        assert prediction.predictor_snapshot["tenure"] == 12
        assert get_customer(session, first["external_id"]).tenure == 20

    duplicate_batch = api_client.post(
        "/api/v1/predictions/batch",
        json={
            "customers": [
                {"customer_id": first["external_id"]},
                {"customer_id": first["external_id"]},
            ]
        },
    )
    assert duplicate_batch.status_code == 422
    assert duplicate_batch.json()["error_code"] == "DUPLICATE_BATCH_CUSTOMER"
    over_limit_batch = api_client.post(
        "/api/v1/predictions/batch",
        json={
            "customers": [
                {"customer_id": first["external_id"]},
                {"customer_id": second["external_id"]},
                {"customer_id": f"API-BATCH-EXTRA-{uuid4().hex}"},
            ]
        },
    )
    assert over_limit_batch.status_code == 422
    assert over_limit_batch.json()["error_code"] == "BATCH_LIMIT_EXCEEDED"
    too_large_page = api_client.get("/api/v1/predictions", params={"offset": 10001})
    assert too_large_page.status_code == 422
    assert api_client.get("/api/v1/predictions").status_code == 200
    assert (
        api_client.get(
            f"/api/v1/customers/{first['external_id']}/predictions",
            params={"limit": 1},
        ).status_code
        == 200
    )
    assert (
        api_client.get("/api/v1/customers/no-such-customer/predictions").status_code
        == 404
    )
    assert api_client.get("/api/v1/predictions/no-such-id").status_code == 400
    assert (
        api_client.get(
            f"/api/v1/customers/{first['external_id']}/predictions",
            params={"offset": 10001},
        ).status_code
        == 422
    )


def test_explanation_generation_is_idempotent_and_get_is_read_only(api_client):
    customer = synthetic_customer(f"API-EXPLAIN-{uuid4().hex}")
    assert api_client.post("/api/v1/customers", json=customer).status_code == 201
    prediction = api_client.post(
        "/api/v1/predictions",
        json={"customer_id": customer["external_id"]},
    ).json()
    prediction_id = prediction["prediction_id"]

    missing = api_client.get(f"/api/v1/predictions/{prediction_id}/explanation")
    assert missing.status_code == 404
    first = api_client.post(f"/api/v1/predictions/{prediction_id}/explanation")
    second = api_client.post(f"/api/v1/predictions/{prediction_id}/explanation")
    assert first.status_code == second.status_code == 200
    assert first.json()["explanation_id"] == second.json()["explanation_id"]
    assert first.json()["explained_output_space"] == "raw_xgboost_margin"
    assert abs(first.json()["additivity_residual"]) < 1e-4
    assert len(first.json()["original_feature_contributions"]) == 19
    retrieved = api_client.get(f"/api/v1/predictions/{prediction_id}/explanation")
    assert retrieved.status_code == 200
    assert retrieved.json() == first.json()
    invalid = api_client.get("/api/v1/predictions/not-a-uuid")
    assert invalid.status_code == 400
    assert "traceback" not in invalid.text.lower()
    assert "sqlalchemy" not in invalid.text.lower()


def test_recommendation_requires_explanation_and_uses_static_fallback(
    api_client, api_runtime
):
    _, factory, calls = api_runtime
    customer = synthetic_customer(f"API-RECOMMEND-{uuid4().hex}")
    assert api_client.post("/api/v1/customers", json=customer).status_code == 201
    prediction_id = api_client.post(
        "/api/v1/predictions",
        json={"customer_id": customer["external_id"]},
    ).json()["prediction_id"]

    missing = api_client.post(f"/api/v1/predictions/{prediction_id}/recommendation")
    assert missing.status_code == 409
    assert missing.json()["error_code"] == "EXPLANATION_REQUIRED"
    assert calls == []

    explanation = api_client.post(f"/api/v1/predictions/{prediction_id}/explanation")
    assert explanation.status_code == 200
    result = api_client.post(f"/api/v1/predictions/{prediction_id}/recommendation")
    assert result.status_code == 200
    payload = result.json()
    assert payload["generation_source"] == "fallback"
    assert payload["recommendation"]["action_id"] == "HUMAN_REVIEW"
    assert payload["recommendation"]["human_approval_required"] is True
    assert payload["recommendation"]["rendering_version"] == "3"
    assert payload["prompt_version"] == "3"
    assert payload["policy_version"] == "1"
    assert calls == [(prediction_id, False)]
    with session_scope(factory) as session:
        session.add(
            RecommendationRecord(
                id=payload["recommendation_id"],
                prediction_id=prediction_id,
                explanation_id=payload["explanation_id"],
                action_id=payload["recommendation"]["action_id"],
                payload=payload["recommendation"],
                provider=payload["provider"],
                model=payload["model"],
                prompt_version="3",
                policy_version="1",
                generation_source="fallback",
                request_fingerprint="a" * 64,
                attempt=1,
                latency_ms=0.0,
            )
        )

    regenerated = api_client.post(
        f"/api/v1/predictions/{prediction_id}/recommendation",
        params={"regenerate_fallback": True},
    )
    assert regenerated.status_code == 200
    assert calls[-1] == (prediction_id, True)
    history = api_client.get(f"/api/v1/predictions/{prediction_id}/recommendations")
    assert history.status_code == 200
    assert history.json()["count"] == 1
    assert history.json()["recommendations"][0]["generation_source"] == "fallback"
    assert (
        api_client.get(
            f"/api/v1/predictions/{prediction_id}/recommendations",
            params={"limit": 1},
        ).json()["count"]
        == 1
    )
    assert (
        api_client.get(
            f"/api/v1/predictions/{prediction_id}/recommendations",
            params={"offset": 10001},
        ).status_code
        == 422
    )
    assert (
        api_client.get("/api/v1/predictions/not-a-uuid/recommendations").status_code
        == 400
    )
    assert len(calls) == 2


def test_recommendation_route_uses_mocked_structured_llm(api_client, api_runtime):
    application, factory, _ = api_runtime

    class MockStructuredLLM:
        def with_structured_output(self, schema, include_raw=False):
            assert schema is LLMSelection
            assert include_raw
            return self

        def invoke(self, prompt):
            return {
                "parsed": LLMSelection.model_validate(
                    {
                        "action_id": "CONTRACT_REVIEW",
                        "evidence_ids": ["attr:Contract", "prediction:risk"],
                        "reason_codes": ["MONTH_TO_MONTH", "PREDICTED_CHURN_RISK"],
                        "human_review_required": True,
                    }
                ),
                "raw": type("Raw", (), {"usage_metadata": {}})(),
            }

    application.state.recommendation_runner = (
        lambda selected_factory, prediction_id, *, regenerate_fallback=False: (
            recommend_prediction(
                selected_factory,
                prediction_id,
                llm=MockStructuredLLM(),
                regenerate_fallback=regenerate_fallback,
            )
        )
    )
    customer = synthetic_customer(f"API-LLM-{uuid4().hex}")
    customer.update(
        tenure=1,
        Contract="Month-to-month",
        TechSupport="No",
        OnlineSecurity="No",
        MonthlyCharges=95.0,
        TotalCharges=95.0,
    )
    prediction = api_client.post("/api/v1/predictions", json={"customer": customer})
    assert prediction.status_code == 201
    prediction_id = prediction.json()["prediction_id"]
    assert prediction.json()["predicted_churn"] == 1
    explanation = api_client.post(f"/api/v1/predictions/{prediction_id}/explanation")
    assert explanation.status_code == 200
    first = api_client.post(f"/api/v1/predictions/{prediction_id}/recommendation")
    second = api_client.post(f"/api/v1/predictions/{prediction_id}/recommendation")
    assert first.status_code == second.status_code == 200
    assert first.json()["recommendation_id"] == second.json()["recommendation_id"]
    assert first.json()["generation_source"] == "llm"
    assert first.json()["recommendation"]["action_id"] == "CONTRACT_REVIEW"
    assert first.json()["recommendation"]["human_approval_required"] is True
    assert first.json()["prompt_version"] == "3"
    assert first.json()["policy_version"] == "1"
    history = api_client.get(f"/api/v1/predictions/{prediction_id}/recommendations")
    assert history.status_code == 200
    assert history.json()["count"] == 1
    with session_scope(factory) as session:
        stored = session.get(RecommendationRecord, first.json()["recommendation_id"])
        assert stored is not None
        assert stored.generation_source == "llm"


def test_batch_rollback_body_limit_and_safe_database_errors(
    api_client, api_runtime, monkeypatch
):
    _, factory, _ = api_runtime
    first_id = f"API-ROLLBACK-A-{uuid4().hex}"
    second_id = f"API-ROLLBACK-B-{uuid4().hex}"
    first, second = synthetic_customer(first_id), synthetic_customer(second_id)
    import retention.api.predictions as routes

    insert = routes.insert_prediction
    count = 0

    def fail_second(*args, **kwargs):
        nonlocal count
        count += 1
        if count == 2:
            raise RuntimeError("internal database detail")
        return insert(*args, **kwargs)

    monkeypatch.setattr(routes, "insert_prediction", fail_second)
    failed = api_client.post(
        "/api/v1/predictions/batch",
        json={"customers": [{"customer": first}, {"customer": second}]},
    )
    assert failed.status_code == 500
    assert failed.json()["error_code"] == "INTERNAL_ERROR"
    assert "internal database detail" not in failed.text
    assert "traceback" not in failed.text.lower()
    with session_scope(factory) as session:
        assert get_customer(session, first_id) is None
        assert get_customer(session, second_id) is None

    oversized = api_client.post(
        "/api/v1/customers",
        content=b"x" * 2048,
        headers={"Content-Type": "application/json"},
    )
    assert oversized.status_code == 413
    assert oversized.json()["error_code"] == "REQUEST_TOO_LARGE"

    engine = factory.kw["bind"]
    original_connect = engine.connect

    def database_failure(*args, **kwargs):
        raise SQLAlchemyError("secret SQL details")

    monkeypatch.setattr(engine, "connect", database_failure)
    readiness = api_client.get("/health/ready")
    assert readiness.status_code == 503
    assert "secret SQL details" not in readiness.text
    monkeypatch.setattr(engine, "connect", original_connect)


def test_missing_runtime_resources_return_safe_unavailable_responses(
    api_client, api_runtime
):
    application, _, _ = api_runtime
    original_predictor = application.state.predictor
    application.state.predictor = None
    ready = api_client.get("/health/ready")
    assert ready.status_code == 503
    assert ready.json()["dependencies"]["model"] == "unavailable"
    prediction = api_client.post(
        "/api/v1/predictions", json={"customer_id": "unavailable"}
    )
    assert prediction.status_code == 503
    assert prediction.json()["error_code"] == "MODEL_UNAVAILABLE"
    application.state.predictor = original_predictor

    original_factory = application.state.session_factory
    application.state.session_factory = None
    unavailable = api_client.get("/api/v1/customers")
    assert unavailable.status_code == 503
    assert unavailable.json()["error_code"] == "DATABASE_UNAVAILABLE"
    assert api_client.get("/health/ready").status_code == 503
    application.state.session_factory = original_factory


def test_dashboard_portfolio_uses_latest_prediction_per_customer(api_client):
    baseline = api_client.get("/api/v1/dashboard/portfolio").json()
    first = synthetic_customer(f"API-PORTFOLIO-A-{uuid4().hex}")
    second = synthetic_customer(f"API-PORTFOLIO-B-{uuid4().hex}")
    unscored = synthetic_customer(f"API-PORTFOLIO-C-{uuid4().hex}")
    for customer in (first, second, unscored):
        assert api_client.post("/api/v1/customers", json=customer).status_code == 201
    one = api_client.post(
        "/api/v1/predictions", json={"customer_id": first["external_id"]}
    ).json()
    repeated = api_client.post(
        "/api/v1/predictions", json={"customer_id": first["external_id"]}
    ).json()
    two = api_client.post(
        "/api/v1/predictions", json={"customer_id": second["external_id"]}
    ).json()
    assert one["churn_probability"] == repeated["churn_probability"]
    response = api_client.get("/api/v1/dashboard/portfolio", params={"limit": 1})
    assert response.status_code == 200, response.json()
    report = response.json()
    assert report["total_customers"] == baseline["total_customers"] + 3
    assert report["scored_customers"] == baseline["scored_customers"] + 2
    assert report["high_risk_customers"] == baseline["high_risk_customers"] + sum(
        item["predicted_churn"] for item in (repeated, two)
    )
    weighted_total = (
        (baseline["average_probability"] or 0) * baseline["scored_customers"]
        + repeated["churn_probability"]
        + two["churn_probability"]
    )
    assert report["average_probability"] == pytest.approx(
        weighted_total / report["scored_customers"]
    )
    assert len(report["priority_customers"]) == 1
    assert (
        sum(group["customers"] for group in report["class_distribution"])
        == report["scored_customers"]
    )
    assert (
        sum(group["customers"] for group in report["contract_distribution"])
        == report["scored_customers"]
    )
    assert (
        api_client.get("/api/v1/dashboard/portfolio", params={"limit": 101}).status_code
        == 422
    )
