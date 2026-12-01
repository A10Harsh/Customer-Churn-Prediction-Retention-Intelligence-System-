"""Read-only access to sanitized reports produced by the monitoring CLI."""

import json
from pathlib import Path

from fastapi import APIRouter, Depends, Query

from retention.api.dependencies import require_api_key
from retention.monitoring.config import MonitoringConfig

router = APIRouter(
    prefix="/monitoring", tags=["monitoring"], dependencies=[Depends(require_api_key)]
)


def _reports():
    directory = MonitoringConfig.load().report_dir
    return sorted(directory.glob("*.json"), reverse=True) if directory.is_dir() else []


def _read(path: Path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(value, dict)
            or "state" not in value
            or "report_id" not in value
        ):
            return None
        return value
    except (OSError, ValueError):
        return None


@router.get("/status")
def status():
    for path in _reports():
        value = _read(path)
        if value is not None and not value.get("synthetic"):
            return {
                "available": True,
                "state": value["state"],
                "last_report_at": value["created_at"],
                "unique_customers": value["current"]["unique_customers"],
                "minimum_unique_customers": (
                    MonitoringConfig.load().min_unique_customers
                ),
                "report_id": value["report_id"],
            }
    return {
        "available": False,
        "state": "INSUFFICIENT_DATA",
        "last_report_at": None,
        "unique_customers": 0,
        "minimum_unique_customers": (MonitoringConfig.load().min_unique_customers),
        "report_id": None,
    }


@router.get("/latest")
def latest():
    for path in _reports():
        value = _read(path)
        if value is not None and not value.get("synthetic"):
            return {"available": True, "report": value}
    return {"available": False, "report": None}


@router.get("/history")
def history(
    limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0, le=10000)
):
    values = [
        value
        for path in _reports()
        if (value := _read(path)) is not None and not value.get("synthetic")
    ]
    return {
        "total": len(values),
        "limit": limit,
        "offset": offset,
        "items": [
            {
                "report_id": v["report_id"],
                "created_at": v["created_at"],
                "state": v["state"],
                "unique_customers": v["current"]["unique_customers"],
                "drifted_feature_pct": v["feature_drift"]["drifted_feature_pct"],
                "prediction_psi": v["prediction"]["psi"],
            }
            for v in values[offset : offset + limit]
        ],
    }
