"""Input checks and presentation calculations independent of Streamlit."""

import hashlib
import io
import json
import time
from decimal import Decimal, InvalidOperation

import pandas as pd

CATEGORIES = {
    "gender": ("Female", "Male"),
    "Partner": ("No", "Yes"),
    "Dependents": ("No", "Yes"),
    "PhoneService": ("No", "Yes"),
    "MultipleLines": ("No", "Yes", "No phone service"),
    "InternetService": ("DSL", "Fiber optic", "No"),
    "OnlineSecurity": ("No", "Yes", "No internet service"),
    "OnlineBackup": ("No", "Yes", "No internet service"),
    "DeviceProtection": ("No", "Yes", "No internet service"),
    "TechSupport": ("No", "Yes", "No internet service"),
    "StreamingTV": ("No", "Yes", "No internet service"),
    "StreamingMovies": ("No", "Yes", "No internet service"),
    "Contract": ("Month-to-month", "One year", "Two year"),
    "PaperlessBilling": ("No", "Yes"),
    "PaymentMethod": (
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ),
}
NUMERIC = ("SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges")
PREDICTORS = tuple(CATEGORIES) + NUMERIC
COLUMNS = ("external_id",) + PREDICTORS
INTERNET_FIELDS = (
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)


def validate_customer(payload: dict) -> dict:
    if set(payload) != set(COLUMNS):
        raise ValueError(
            "Customer input must contain external_id and exactly 19 predictor fields"
        )
    customer_id = str(payload["external_id"]).strip()
    if not customer_id or len(customer_id) > 128:
        raise ValueError("Customer ID must contain 1–128 characters")
    result = {"external_id": customer_id}
    for name, options in CATEGORIES.items():
        if payload[name] not in options:
            raise ValueError(f"Invalid {name}")
        result[name] = payload[name]
    for name in NUMERIC:
        raw = payload[name]
        if isinstance(raw, bool):
            raise ValueError(f"Invalid {name}")
        try:
            number = Decimal(str(raw))
        except (InvalidOperation, ValueError) as exc:
            raise ValueError(f"Invalid {name}") from exc
        if not number.is_finite() or number < 0:
            raise ValueError(f"Invalid {name}")
        if name in {"SeniorCitizen", "tenure"}:
            if number != number.to_integral_value():
                raise ValueError(f"{name} must be a whole number")
            if name == "tenure" and number > 2_147_483_647:
                raise ValueError("tenure exceeds the supported range")
            result[name] = int(number)
        else:
            if number.as_tuple().exponent < -4:
                raise ValueError(f"{name} allows at most four decimal places")
            if number >= (10**8 if name == "MonthlyCharges" else 10**10):
                raise ValueError(f"{name} exceeds the supported range")
            result[name] = float(number)
    if result["SeniorCitizen"] not in {0, 1}:
        raise ValueError("SeniorCitizen must be 0 or 1")
    if (result["PhoneService"] == "No") != (
        result["MultipleLines"] == "No phone service"
    ):
        raise ValueError("PhoneService and MultipleLines are inconsistent")
    for name in INTERNET_FIELDS:
        if (result["InternetService"] == "No") != (
            result[name] == "No internet service"
        ):
            raise ValueError(f"InternetService and {name} are inconsistent")
    return result


def parse_batch_csv(
    content: bytes, *, max_rows: int = 100, max_bytes: int = 1_000_000
) -> list[dict]:
    if len(content) > max_bytes:
        raise ValueError("CSV exceeds the 1 MB upload limit")
    try:
        frame = pd.read_csv(io.BytesIO(content), dtype=str, keep_default_na=False)
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        raise ValueError("CSV could not be read") from exc
    if set(frame.columns) != set(COLUMNS) or len(frame.columns) != len(COLUMNS):
        raise ValueError(
            "CSV must contain exactly external_id and the 19 predictor columns; "
            "target labels are not accepted"
        )
    if not 1 <= len(frame) <= max_rows:
        raise ValueError(f"CSV must contain 1–{max_rows} rows")
    records = []
    errors = []
    identifiers = set()
    for row_number, row in enumerate(frame.to_dict(orient="records"), start=2):
        try:
            record = validate_customer(row)
            if record["external_id"] in identifiers:
                raise ValueError("Duplicate customer ID")
            identifiers.add(record["external_id"])
            records.append(record)
        except ValueError as exc:
            errors.append(f"Row {row_number}: {exc}")
    if errors:
        raise ValueError(
            "; ".join(errors[:10])
            + (f"; and {len(errors) - 10} more" if len(errors) > 10 else "")
        )
    return records


def synthetic_template() -> bytes:
    sample = {
        "external_id": "SYNTHETIC-EXAMPLE-001",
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
    return pd.DataFrame([sample], columns=COLUMNS).to_csv(index=False).encode()


def probability(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def prediction_view(prediction: dict) -> dict:
    risk = int(prediction["predicted_churn"])
    return {
        "probability": probability(float(prediction["churn_probability"])),
        "class_label": "High risk" if risk else "Below threshold",
        "threshold": probability(float(prediction["threshold"])),
        "interpretation": (
            "The calibrated probability meets or exceeds the frozen decision threshold."
            if risk
            else "The calibrated probability is below the frozen decision threshold."
        ),
    }


def remember_selection(
    state: dict, *, customer_id=None, prediction_id=None, refresh_widgets=False
):
    if customer_id is not None and customer_id != state.get("customer_id"):
        state["customer_id"] = customer_id
        state.pop("prediction_id", None)
    if prediction_id is not None:
        state["prediction_id"] = prediction_id
    if refresh_widgets:
        state.pop("explanation_prediction_id", None)
        state.pop("action_prediction_id", None)


def claim_submission(state: dict, operation: str, payload: dict, *, now=None) -> bool:
    """Suppress an identical form submission during a short rerun window."""
    timestamp = time.monotonic() if now is None else now
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()
    key = f"submission:{operation}"
    previous = state.get(key)
    if previous and previous[0] == digest and timestamp - previous[1] < 3:
        return False
    state[key] = (digest, timestamp)
    return True


def release_submission(state: dict, operation: str):
    state.pop(f"submission:{operation}", None)


def cached_read(state: dict, key: str, fetch, *, ttl_seconds: float = 15, now=None):
    """Keep API reads only in the current Streamlit session for a short period."""
    timestamp = time.monotonic() if now is None else now
    cache = state.setdefault("api_reads", {})
    prior = cache.get(key)
    if prior and timestamp - prior[0] < ttl_seconds:
        return prior[1]
    value = fetch()
    cache[key] = (timestamp, value)
    return value


def invalidate_reads(state: dict):
    state.pop("api_reads", None)
