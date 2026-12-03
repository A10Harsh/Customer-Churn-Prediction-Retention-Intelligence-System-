"""Focused monitoring policy, provenance, and API tests."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from retention.api.monitoring import router
from retention.database.inference import FROZEN_THRESHOLD, MODEL_NAME, MODEL_VERSION
from retention.database.validation import COLUMNS, NUMERIC
from retention.monitoring.config import MonitoringConfig
from retention.monitoring.current import collect_current
from retention.monitoring.drift import calculate_drift
from retention.monitoring.operational import record_request, summarize_requests
from retention.monitoring.psi import population_stability_index, psi_severity
from retention.monitoring.reference import prepare_reference
from retention.monitoring.report import build_summary, save_summary


def test_reference_excludes_identifiers_and_detects_tamper(tmp_path):
    frame, metadata = prepare_reference(tmp_path)
    assert len(frame) == 5634
    assert set(frame) == {*COLUMNS, "churn_probability"}
    assert metadata["scores"].startswith("in_sample")
    bad = tmp_path / "bad.parquet"
    bad.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="fingerprint"):
        prepare_reference(tmp_path, source=bad)


def test_psi_edge_cases():
    assert population_stability_index(
        [1] * 20, [1] * 20, numeric=True
    ) == pytest.approx(0)
    assert population_stability_index(["a"] * 20, ["b"] * 20, numeric=False) > 0.25
    assert population_stability_index([], [1], numeric=True) is None
    assert psi_severity(0.10, 0.10, 0.25) == "WARNING"
    assert psi_severity(0.26, 0.10, 0.25) == "CRITICAL"
    assert np.isfinite(population_stability_index([0, 0, 1, 1], [-5, 5], numeric=True))


def test_evidently_stable_and_shifted(tmp_path):
    reference, _ = prepare_reference(tmp_path)
    config = MonitoringConfig.load()
    current = reference.sample(n=300, random_state=42).copy()
    stable, counts, _ = calculate_drift(reference, current, config)
    assert counts["eligible_features"] == 19
    assert counts["drifted_feature_pct"] < 20
    current["Contract"] = "Month-to-month"
    current["InternetService"] = "Fiber optic"
    current["tenure"] = (current["tenure"] + 30).clip(upper=72)
    current["MonthlyCharges"] += 30
    shifted, _, _ = calculate_drift(reference, current, config)
    changed = {v["feature"]: v for v in shifted}
    assert all(
        changed[name]["drifted"]
        for name in ("Contract", "InternetService", "tenure", "MonthlyCharges")
    )
    assert not any(v["drifted"] for v in stable)


def test_insufficient_state_and_strict_report(tmp_path):
    reference, metadata = prepare_reference(tmp_path)
    current = pd.DataFrame(columns=[*COLUMNS, "churn_probability", "predicted_churn"])
    now = datetime.now(UTC)
    counts = {
        "window_start": (now - timedelta(days=30)).isoformat(),
        "window_end": now.isoformat(),
        "total_prediction_events": 0,
        "unique_customers": 0,
        "incompatible_events": 0,
        "invalid_events": 0,
        "truncated": False,
    }
    ops = summarize_requests(since=now, events=[])
    summary = build_summary(
        reference,
        current,
        metadata,
        counts,
        [],
        {
            "eligible_features": 0,
            "untested_features": 19,
            "drifted_features": 0,
            "drifted_feature_pct": None,
        },
        ops,
        MonitoringConfig.load(),
    )
    assert summary["state"] == "INSUFFICIENT_DATA"
    path = save_summary(summary, tmp_path)
    assert json.loads(path.read_text())["performance"]["status"] == "UNAVAILABLE"
    assert "NaN" not in path.read_text()


def test_request_metrics_separate_errors(tmp_path, monkeypatch):
    import retention.monitoring.operational as operational

    monkeypatch.setattr(operational, "_STORE", tmp_path / "metrics.jsonl")
    now = datetime.now(UTC)
    for status in [200] * 18 + [422, 503]:
        record_request("/api/v1/predictions", status, 100, when=now)
    record_request("/health/ready", 503, 1, when=now)
    data = summarize_requests(since=now - timedelta(seconds=1))["prediction"]
    assert (data["requests"], data["client_errors"], data["server_errors"]) == (
        20,
        1,
        1,
    )
    assert data["p95_ms"] == 100
    assert data["http_5xx_pct"] == 5


def test_monitoring_api_missing_reports(tmp_path, monkeypatch):
    import retention.api.monitoring as monitoring

    config = MonitoringConfig.load()
    monkeypatch.setattr(
        monitoring.MonitoringConfig,
        "load",
        lambda: SimpleNamespace(
            report_dir=tmp_path, min_unique_customers=config.min_unique_customers
        ),
    )
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    app.dependency_overrides[next(iter(router.dependencies)).dependency] = lambda: None
    with TestClient(app) as client:
        assert (
            client.get("/api/v1/monitoring/status").json()["state"]
            == "INSUFFICIENT_DATA"
        )
        assert client.get("/api/v1/monitoring/latest").json()["available"] is False
        assert client.get("/api/v1/monitoring/history").json()["total"] == 0


def test_current_selection_deduplicates_and_rejects_invalid(tmp_path):
    reference, metadata = prepare_reference(tmp_path)
    snapshot = reference.iloc[0].drop(labels="churn_probability").to_dict()
    now = datetime.now(UTC)
    probability = 0.5

    def row(customer, *, valid=True, fingerprint=None, age=0):
        return SimpleNamespace(
            id=uuid4(),
            customer_id=customer,
            predicted_at=now - timedelta(seconds=age),
            model_name=MODEL_NAME,
            model_version=MODEL_VERSION,
            model_fingerprint=fingerprint or metadata["model_fingerprint"],
            predictor_snapshot=snapshot if valid else {"broken": True},
            churn_probability=probability,
            predicted_churn=1,
            threshold=FROZEN_THRESHOLD,
        )

    class Session:
        def scalar(self, _):
            return 5

        def scalars(self, _):
            return SimpleNamespace(
                all=lambda: [
                    row(1),
                    row(1, age=1),
                    row(2),
                    row(3, valid=False),
                    row(4, fingerprint="x" * 64),
                ]
            )

    frame, counts = collect_current(
        Session(),
        now=now,
        window_days=30,
        max_events=100,
        fingerprint=metadata["model_fingerprint"],
    )
    assert len(frame) == 2
    assert counts["total_prediction_events"] == 5
    assert counts["invalid_events"] == 1
    assert counts["incompatible_events"] == 1
    assert not any("customer" in name.lower() for name in frame.columns)


def test_cli_demo_generates_html_and_strict_json(tmp_path, monkeypatch, capsys):
    from dataclasses import replace

    import retention.monitoring.__main__ as cli

    config = replace(MonitoringConfig.load(), report_dir=tmp_path)
    monkeypatch.setattr(cli.MonitoringConfig, "load", lambda _: config)
    cli.main(["--demo", "stable", "--no-mlflow"])
    result = json.loads(capsys.readouterr().out)
    assert result["state"] == "HEALTHY"
    assert Path(result["html"]).is_file()
    assert json.loads(Path(result["summary"]).read_text())["synthetic"] is True
    cli.main(["--demo", "shifted", "--no-mlflow"])
    result = json.loads(capsys.readouterr().out)
    assert result["state"] == "CRITICAL"
    report = json.loads(Path(result["summary"]).read_text())
    assert report["feature_drift"]["drifted_feature_pct"] >= 20
    assert report["prediction"]["psi"] > 0.25


def test_current_decimal_snapshots_support_large_evidently_report(tmp_path):
    """JSON charge strings become Decimal during validation, then numeric arrays."""
    reference, metadata = prepare_reference(tmp_path)
    snapshots = reference.sample(n=2004, random_state=42).to_dict(orient="records")
    rows = []
    for index, values in enumerate(snapshots):
        probability = values.pop("churn_probability")
        values["MonthlyCharges"] = str(values["MonthlyCharges"])
        values["TotalCharges"] = str(values["TotalCharges"])
        rows.append(
            SimpleNamespace(
                customer_id=index,
                model_name=MODEL_NAME,
                model_version=MODEL_VERSION,
                model_fingerprint=metadata["model_fingerprint"],
                predictor_snapshot=values,
                churn_probability=probability,
                predicted_churn=int(probability >= FROZEN_THRESHOLD),
                threshold=FROZEN_THRESHOLD,
            )
        )
    session = SimpleNamespace(
        scalar=lambda _: len(rows),
        scalars=lambda _: SimpleNamespace(all=lambda: rows),
    )
    current, counts = collect_current(
        session,
        now=datetime.now(UTC),
        window_days=30,
        max_events=3000,
        fingerprint=metadata["model_fingerprint"],
    )
    assert counts["unique_customers"] == 2004
    assert counts["invalid_events"] == 0
    assert all(pd.api.types.is_numeric_dtype(current[name]) for name in NUMERIC)
    _, stats, snapshot = calculate_drift(reference, current, MonitoringConfig.load())
    assert stats["eligible_features"] == 19
    assert snapshot is not None


def test_monitoring_api_reads_only_real_sanitized_reports(tmp_path, monkeypatch):
    import retention.api.monitoring as monitoring

    config = MonitoringConfig.load()
    monkeypatch.setattr(
        monitoring.MonitoringConfig,
        "load",
        lambda: SimpleNamespace(
            report_dir=tmp_path,
            min_unique_customers=config.min_unique_customers,
        ),
    )
    base = {
        "report_id": "real-1",
        "created_at": datetime.now(UTC).isoformat(),
        "state": "INSUFFICIENT_DATA",
        "synthetic": False,
        "current": {"unique_customers": 4},
        "feature_drift": {"drifted_feature_pct": None},
        "prediction": {"psi": None},
    }
    (tmp_path / "2026-real.json").write_text(json.dumps(base))
    (tmp_path / "2027-synthetic.json").write_text(
        json.dumps({**base, "report_id": "synthetic-1", "synthetic": True})
    )
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    app.dependency_overrides[next(iter(router.dependencies)).dependency] = lambda: None
    with TestClient(app) as client:
        assert client.get("/api/v1/monitoring/status").json()["report_id"] == "real-1"
        assert (
            client.get("/api/v1/monitoring/latest").json()["report"]["report_id"]
            == "real-1"
        )
        history = client.get("/api/v1/monitoring/history?limit=1&offset=0").json()
        assert history["total"] == 1
        assert history["items"][0]["report_id"] == "real-1"
        assert client.get("/api/v1/monitoring/history?limit=0").status_code == 422
