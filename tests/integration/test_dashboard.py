"""Portfolio empty-state contract on an isolated PostgreSQL schema."""

from fastapi.testclient import TestClient

from retention.api.app import create_app
from retention.api.config import APISettings
from retention.database.inference import frozen_predictor
from retention.explainability.service import frozen_explanation_service


def test_empty_portfolio_has_no_fabricated_risk_metrics(database):
    app = create_app(
        APISettings(environment="test"),
        engine=database.kw["bind"],
        session_factory=database,
        predictor=frozen_predictor(),
        explanation_service=frozen_explanation_service(),
    )
    with TestClient(app) as client:
        response = client.get("/api/v1/dashboard/portfolio")
    assert response.status_code == 200
    report = response.json()
    assert report["total_customers"] == 0
    assert report["scored_customers"] == 0
    assert report["high_risk_customers"] == 0
    assert report["high_risk_percentage"] is None
    assert report["average_probability"] is None
    assert report["high_risk_monthly_charges_exposure"] is None
    assert report["priority_customers"] == []
    assert report["probability_distribution"] == []
