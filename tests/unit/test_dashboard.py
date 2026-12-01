"""Dashboard client, input, chart, and session behaviour without live services."""

from pathlib import Path

import httpx
import pytest

from app.charts import probability_gauge, shap_ranking, shap_waterfall
from app.client import APIClient, DashboardAPIError
from app.config import DashboardSettings
from app.data import (
    cached_read,
    claim_submission,
    invalidate_reads,
    parse_batch_csv,
    prediction_view,
    probability,
    release_submission,
    remember_selection,
    synthetic_template,
    validate_customer,
)


def test_client_auth_errors_and_disabled_generation():
    seen = []

    def handler(request):
        seen.append(request)
        if request.url.path == "/api/v1/model/info":
            return httpx.Response(200, json={"model_version": "1"})
        return httpx.Response(
            409,
            json={
                "error_code": "EXPLANATION_REQUIRED",
                "message": "Generate an explanation first",
                "request_id": "safe-id",
            },
        )

    settings = DashboardSettings(api_key="secret", enable_recommendations=False)
    with APIClient(settings, transport=httpx.MockTransport(handler)) as client:
        assert client.model_info()["model_version"] == "1"
        assert seen[0].headers["X-API-Key"] == "secret"
        with pytest.raises(DashboardAPIError, match="Generate an explanation first"):
            client.explanation("synthetic-id")
        with pytest.raises(DashboardAPIError, match="disabled"):
            client.create_recommendation("synthetic-id")
    assert len(seen) == 2


def test_client_connectivity_and_page_bounds():
    def unavailable(_):
        raise httpx.ConnectError("secret transport detail")

    with APIClient(
        DashboardSettings(), transport=httpx.MockTransport(unavailable)
    ) as client:
        with pytest.raises(DashboardAPIError, match="API is unavailable") as exc:
            client.readiness()
        assert "secret transport detail" not in str(exc.value)
        with pytest.raises(ValueError, match="Pagination"):
            client.customers(limit=101)


def test_customer_and_batch_validation():
    records = parse_batch_csv(synthetic_template())
    assert len(records) == 1
    assert records[0]["external_id"] == "SYNTHETIC-EXAMPLE-001"
    assert validate_customer(records[0]) == records[0]
    invalid = dict(records[0], PhoneService="No")
    with pytest.raises(ValueError, match="PhoneService"):
        validate_customer(invalid)
    with pytest.raises(ValueError, match="target labels"):
        parse_batch_csv(
            synthetic_template().replace(b"external_id,", b"Churn,external_id,")
        )
    with pytest.raises(ValueError, match="Duplicate customer ID"):
        parse_batch_csv(synthetic_template() + synthetic_template().split(b"\n", 1)[1])
    with pytest.raises(ValueError, match="1 MB"):
        parse_batch_csv(b"x" * 1_000_001)


def test_probability_state_and_duplicate_submission():
    assert probability(None) == "—"
    assert probability(0.3304499866713542) == "33.0%"
    view = prediction_view(
        {
            "churn_probability": 0.4,
            "predicted_churn": 1,
            "threshold": 0.3304499866713542,
        }
    )
    assert view["class_label"] == "High risk"
    assert "frozen" in view["interpretation"]
    state = {"customer_id": "old", "prediction_id": "old-prediction"}
    remember_selection(state, customer_id="new")
    assert "prediction_id" not in state
    remember_selection(state, prediction_id="new-prediction")
    assert state["prediction_id"] == "new-prediction"
    assert claim_submission(state, "prediction", {"customer_id": "new"}, now=10)
    assert not claim_submission(state, "prediction", {"customer_id": "new"}, now=11)
    release_submission(state, "prediction")
    assert claim_submission(state, "prediction", {"customer_id": "new"}, now=11)
    calls = []
    assert cached_read(state, "portfolio", lambda: calls.append(1) or 42, now=10) == 42
    assert cached_read(state, "portfolio", lambda: calls.append(2) or 43, now=11) == 42
    assert calls == [1]
    invalidate_reads(state)
    assert cached_read(state, "portfolio", lambda: 43, now=11) == 43


def test_shap_charts_keep_raw_margin_units():
    explanation = {
        "base_value": -1.0,
        "raw_prediction_margin": -0.5,
        "original_feature_contributions": [
            {
                "feature": "Contract",
                "value": "Month-to-month",
                "raw_margin_contribution": 0.7,
            },
            {"feature": "tenure", "value": 12, "raw_margin_contribution": -0.2},
        ],
    }
    waterfall = shap_waterfall(explanation)
    assert list(waterfall.data[0].measure) == [
        "absolute",
        "relative",
        "relative",
        "total",
    ]
    assert list(waterfall.data[0].y) == [-1.0, 0.7, -0.2, 0]
    assert waterfall.data[0].customdata[-1] == "Final raw margin: -0.500"
    assert "log-odds" in waterfall.layout.yaxis.title.text
    ranking = shap_ranking(explanation)
    assert set(ranking.data[0].y) == {"Contract", "tenure"}
    gauge = probability_gauge({"churn_probability": 0.4, "threshold": 0.33})
    assert gauge.data[0].gauge.threshold.value == 33


def test_all_pages_render_when_backend_is_unavailable(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("DASHBOARD_API_URL", "http://127.0.0.1:8999")
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py")
    ).run(timeout=30)
    pages = app.sidebar.radio[0].options
    assert len(pages) == 7
    assert "Model Monitoring" in pages
    for page in pages:
        app.sidebar.radio[0].set_value(page).run(timeout=30)
        assert not app.exception
        assert app.title
