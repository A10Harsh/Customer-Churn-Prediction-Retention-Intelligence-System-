"""Sanitized, strict summaries and deterministic severity policy."""

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from retention.monitoring.psi import population_stability_index, psi_severity

_ORDER = {"HEALTHY": 0, "WARNING": 1, "CRITICAL": 2}


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.integer, np.floating)):
        return _clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def build_summary(
    reference,
    current,
    metadata,
    counts,
    features,
    drift_stats,
    operational,
    config,
    *,
    synthetic=False,
):
    alerts = []

    def add(state, source, metric, observed, threshold, investigation):
        alerts.append(
            {
                "severity": state,
                "source": source,
                "metric": metric,
                "observed": observed,
                "threshold": threshold,
                "investigation": investigation,
            }
        )

    sufficient = len(current) >= config.min_unique_customers and not counts.get(
        "truncated"
    )
    if not sufficient:
        add(
            "INSUFFICIENT_DATA",
            "sample",
            "unique_customers",
            len(current),
            config.min_unique_customers,
            "Collect more matching prediction snapshots in the monitoring window.",
        )
    if counts.get("truncated"):
        add(
            "INSUFFICIENT_DATA",
            "sample",
            "max_events",
            counts["total_prediction_events"],
            config.max_events,
            "Increase the bounded scan or shorten the window.",
        )
    if counts["invalid_events"]:
        add(
            "CRITICAL",
            "data_quality",
            "invalid_events",
            counts["invalid_events"],
            0,
            "Inspect persisted snapshot validation and inference contracts.",
        )
    if counts["incompatible_events"]:
        add(
            "WARNING",
            "provenance",
            "incompatible_events",
            counts["incompatible_events"],
            0,
            "Check version routing and deployment history.",
        )
    probability = {
        "psi": None,
        "psi_severity": "UNTESTED",
        "reference_mean": float(reference["churn_probability"].mean()),
        "current_mean": None,
        "reference_quantiles": {
            str(q): float(reference["churn_probability"].quantile(q))
            for q in (0.05, 0.5, 0.95)
        },
        "current_quantiles": None,
        "current_high_risk_pct": None,
        "histogram": None,
    }
    if len(current):
        value = population_stability_index(
            reference["churn_probability"], current["churn_probability"], numeric=True
        )
        probability.update(
            {
                "psi": value,
                "psi_severity": psi_severity(
                    value, config.psi_warning, config.psi_critical
                ),
                "current_mean": float(current["churn_probability"].mean()),
                "current_quantiles": {
                    str(q): float(current["churn_probability"].quantile(q))
                    for q in (0.05, 0.5, 0.95)
                },
                "current_high_risk_pct": float(100 * current["predicted_churn"].mean()),
            }
        )
        edges = np.linspace(0, 1, 11)
        probability["histogram"] = {
            "bins": [float(x) for x in edges],
            "reference_pct": (
                100
                * np.histogram(reference["churn_probability"], bins=edges)[0]
                / len(reference)
            ).tolist(),
            "current_pct": (
                100
                * np.histogram(current["churn_probability"], bins=edges)[0]
                / len(current)
            ).tolist(),
        }
    if sufficient:
        share = drift_stats["drifted_feature_pct"]
        if share is not None and share >= config.feature_drift_critical_pct:
            add(
                "CRITICAL",
                "feature_drift",
                "drifted_feature_pct",
                share,
                config.feature_drift_critical_pct,
                "Inspect changed features, data pipeline, and cohort mix.",
            )
        elif share is not None and share >= config.feature_drift_warning_pct:
            add(
                "WARNING",
                "feature_drift",
                "drifted_feature_pct",
                share,
                config.feature_drift_warning_pct,
                "Inspect changed features and cohort mix.",
            )
        for item in features:
            if item["psi_severity"] in ("WARNING", "CRITICAL"):
                add(
                    item["psi_severity"],
                    "feature_psi",
                    item["feature"],
                    item["psi"],
                    config.psi_critical
                    if item["psi_severity"] == "CRITICAL"
                    else config.psi_warning,
                    "Compare reference and current distributions.",
                )
        if probability["psi_severity"] in ("WARNING", "CRITICAL"):
            add(
                probability["psi_severity"],
                "prediction_psi",
                "probability_psi",
                probability["psi"],
                config.psi_critical
                if probability["psi_severity"] == "CRITICAL"
                else config.psi_warning,
                "Review score distribution and upstream feature changes.",
            )
    prediction_ops = operational["prediction"]
    for key, warning, critical, label in [
        (
            "p95_ms",
            config.latency_p95_warning_ms,
            config.latency_p95_critical_ms,
            "prediction_latency",
        ),
        (
            "http_5xx_pct",
            config.http_5xx_warning_pct,
            config.http_5xx_critical_pct,
            "prediction_5xx",
        ),
    ]:
        value = prediction_ops[key]
        if value is not None and value >= critical:
            add(
                "CRITICAL",
                "operational",
                label,
                value,
                critical,
                "Inspect API logs and dependency health.",
            )
        elif value is not None and value >= warning:
            add(
                "WARNING",
                "operational",
                label,
                value,
                warning,
                "Inspect API latency and failures.",
            )
    state = (
        max(
            (a["severity"] for a in alerts if a["severity"] in _ORDER),
            key=_ORDER.get,
            default="HEALTHY",
        )
        if sufficient
        else "INSUFFICIENT_DATA"
    )
    alerts.sort(key=lambda x: -_ORDER.get(x["severity"], -1))
    return _clean(
        {
            "report_id": str(uuid4()),
            "created_at": datetime.now(UTC).isoformat(),
            "state": state,
            "synthetic": synthetic,
            "policy_version": config.policy_version,
            "window": {"start": counts["window_start"], "end": counts["window_end"]},
            "reference": metadata,
            "current": counts,
            "feature_drift": drift_stats,
            "features": features,
            "prediction": probability,
            "operational": operational,
            "performance": {
                "status": "UNAVAILABLE",
                "reason": "No matched post-prediction outcomes are stored.",
            },
            "alerts": alerts,
        }
    )


def save_summary(summary: dict, report_dir: Path, snapshot=None):
    report_dir.mkdir(parents=True, exist_ok=True)
    stem = (
        summary["created_at"].replace(":", "").replace("+00:00", "Z").replace(".", "-")
        + "_"
        + summary["report_id"]
    )
    path = report_dir / f"{stem}.json"
    path.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    if snapshot is not None:
        snapshot.save_html(str(report_dir / f"{stem}.html"))
    return path
