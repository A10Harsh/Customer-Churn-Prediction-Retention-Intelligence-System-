"""Bounded, payload-free local request metrics for a single host."""

import fcntl
import json
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock

import numpy as np

_LOCK = Lock()
_EVENTS = deque(maxlen=5000)
_STORE = Path("reports/generated/monitoring/request_metrics.jsonl")


def record_request(
    path: str, status: int, duration_ms: float, *, method: str = "POST", when=None
):
    if path.startswith("/health/"):
        return
    group = (
        "prediction"
        if method == "POST"
        and path in ("/api/v1/predictions", "/api/v1/predictions/batch")
        else "other"
    )
    event = {
        "at": (when or datetime.now(UTC)).isoformat(),
        "group": group,
        "status": int(status),
        "duration_ms": round(float(duration_ms), 3),
    }
    with _LOCK:
        _EVENTS.append(event)
        try:
            _STORE.parent.mkdir(parents=True, exist_ok=True)
            with _STORE.open("a+", encoding="utf-8") as handle:
                fcntl.flock(handle, fcntl.LOCK_EX)
                handle.write(json.dumps(event, separators=(",", ":")) + "\n")
                handle.flush()
                handle.seek(0)
                lines = handle.readlines()[-5000:]
                handle.seek(0)
                handle.truncate()
                handle.writelines(lines)
                fcntl.flock(handle, fcntl.LOCK_UN)
        except OSError:
            pass


def summarize_requests(*, since: datetime, events=None):
    if events is not None:
        source = list(events)
    else:
        try:
            with _STORE.open(encoding="utf-8") as handle:
                fcntl.flock(handle, fcntl.LOCK_SH)
                source = [json.loads(line) for line in handle]
                fcntl.flock(handle, fcntl.LOCK_UN)
        except (OSError, ValueError):
            source = list(_EVENTS)
    output = {}
    for group in ("prediction", "other"):
        rows = [
            row
            for row in source
            if row["group"] == group and datetime.fromisoformat(row["at"]) >= since
        ]
        durations = [row["duration_ms"] for row in rows]
        n = len(rows)
        output[group] = {
            "requests": n,
            "successes": sum(200 <= row["status"] < 400 for row in rows),
            "client_errors": sum(400 <= row["status"] < 500 for row in rows),
            "server_errors": sum(row["status"] >= 500 for row in rows),
            "http_5xx_pct": 100 * sum(row["status"] >= 500 for row in rows) / n
            if n
            else None,
            "p50_ms": float(np.percentile(durations, 50)) if n >= 20 else None,
            "p95_ms": float(np.percentile(durations, 95)) if n >= 20 else None,
            "p99_ms": float(np.percentile(durations, 99)) if n >= 20 else None,
        }
    return output
