"""Read immutable prediction-time snapshots for a bounded UTC window."""

from collections import Counter
from datetime import UTC, datetime, timedelta
from math import isfinite

import pandas as pd
from sqlalchemy import func, select

from retention.database.inference import FROZEN_THRESHOLD, MODEL_NAME, MODEL_VERSION
from retention.database.models import Prediction
from retention.database.validation import COLUMNS, NUMERIC, validate_predictors


def collect_current(
    session, *, now: datetime, window_days: int, max_events: int, fingerprint: str
):
    if now.tzinfo is None:
        raise ValueError("Monitoring clock must be timezone-aware")
    end = now.astimezone(UTC)
    start = end - timedelta(days=window_days)
    base = select(Prediction).where(
        Prediction.predicted_at >= start, Prediction.predicted_at < end
    )
    total = session.scalar(select(func.count()).select_from(base.subquery())) or 0
    rows = session.scalars(
        base.order_by(Prediction.predicted_at.desc(), Prediction.id.desc()).limit(
            max_events + 1
        )
    ).all()
    truncated = len(rows) > max_events
    rows = rows[:max_events]
    valid = []
    invalid = 0
    incompatible = 0
    seen = set()
    affected = Counter()
    for row in rows:
        if (row.model_name, row.model_version, row.model_fingerprint) != (
            MODEL_NAME,
            MODEL_VERSION,
            fingerprint,
        ):
            incompatible += 1
            continue
        try:
            snapshot = validate_predictors(row.predictor_snapshot)
            probability = float(row.churn_probability)
            threshold = float(row.threshold)
            if (
                not isfinite(probability)
                or not 0 <= probability <= 1
                or abs(threshold - FROZEN_THRESHOLD) > 1e-12
                or row.predicted_churn != int(probability >= threshold)
            ):
                raise ValueError("Invalid stored prediction")
        except (TypeError, ValueError, AttributeError) as exc:
            invalid += 1
            raw = row.predictor_snapshot
            if isinstance(raw, dict):
                for name in set(COLUMNS) - set(raw):
                    affected[name] += 1
                for name in COLUMNS:
                    if name in str(exc):
                        affected[name] += 1
                        break
            if "prediction" in str(exc).lower():
                affected["churn_probability_or_class"] += 1
            continue
        if row.customer_id in seen:
            continue
        seen.add(row.customer_id)
        valid.append(
            {
                **{key: snapshot[key] for key in COLUMNS},
                "churn_probability": probability,
                "predicted_churn": row.predicted_churn,
            }
        )
    frame = pd.DataFrame(
        valid, columns=[*COLUMNS, "churn_probability", "predicted_churn"]
    )
    # Validation preserves monetary precision as Decimal for database writes.
    # Evidently/NumPy require numeric arrays, not object arrays of Decimal values.
    for name in NUMERIC:
        frame[name] = pd.to_numeric(frame[name], errors="raise")
    return frame, {
        "window_start": start.isoformat(),
        "window_end": end.isoformat(),
        "total_prediction_events": total,
        "scanned_events": len(rows),
        "unique_customers": len(frame),
        "incompatible_events": incompatible,
        "invalid_events": invalid,
        "affected_fields": dict(sorted(affected.items())),
        "truncated": truncated,
    }
