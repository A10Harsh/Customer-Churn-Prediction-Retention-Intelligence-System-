# REST API

The FastAPI application exposes the frozen calibrated predictor and existing
customer, SHAP, and recommendation persistence services. It does not duplicate
model preprocessing, explanation aggregation, or recommendation policy logic.
No database migration is needed; the application expects Alembic revision
`0003_recommendations`.

## Install and start

Use the project-supported Python version and install the API dependencies with
the existing package:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
cp .env.example .env
```

Set `DATABASE_URL` in the process environment to a PostgreSQL
`postgresql+psycopg` URL whose schema has already been migrated. Do not copy
production credentials into `.env.example` or commit them. API development,
startup, prediction, and explanation do not require a Google/Gemini key.

The default `configs/api.yaml` is explicitly local-development configuration:

```bash
python -m retention.api
```

This binds to `127.0.0.1:8000`. Swagger UI is at `/docs`, ReDoc at `/redoc`,
and the OpenAPI document at `/openapi.json`. `request_timeout_seconds` bounds
request-body receipt and configures Uvicorn's keep-alive timeout. Because
inference and database handlers are synchronous, this setting does not cancel
an in-progress operation; configure an upstream request deadline at the
deployment proxy if one is required.

## Configuration and authentication

`configs/api.yaml` contains non-secret defaults for host, port, API prefix,
batch/pagination limits, request-body size, keep-alive timeout, and explicit
CORS origins. Environment variables override the deployment-sensitive values:

| Variable | Purpose |
| --- | --- |
| `API_ENV` | `development` permits unauthenticated local use only when no API key is configured; any other environment requires a key. |
| `API_KEY` | Service-level key. When set, every business endpoint requires `X-API-Key`, including in development. |
| `API_AUTH_REQUIRED` | Explicitly require authentication in local/test environments; deployment environments always require it. |
| `API_HOST`, `API_PORT` | Uvicorn bind address and port. |
| `API_ALLOWED_ORIGINS` | Optional comma-separated exact origins; wildcard origins are rejected. |
| `DATABASE_URL` | PostgreSQL application connection. Secrets are read from the environment. |
| `GOOGLE_API_KEY` | Optional future/manual Gemini activation; never required for app startup or health checks. |

When authentication is enabled, deployment startup fails closed if `API_KEY` is
missing or shorter than 32 characters. The API compares keys in constant time
and does not log the supplied key. This initial API-key check is service-level
protection, **not** per-user identity, tenant isolation, or full authorization.
Use a proper identity/access-control layer before exposing customer records to
multiple user groups.

All business endpoints are protected when API-key authentication is enabled.
`/health/live` and `/health/ready` remain unauthenticated and expose only
dependency status. Readiness does not contact Gemini; the optional `genai`
field only indicates whether `GOOGLE_API_KEY` is configured.

## Endpoint summary

All business endpoints are under `/api/v1`.

| Method and path | Purpose |
| --- | --- |
| `GET /health/live` | Process liveness. |
| `GET /health/ready` | Frozen model and PostgreSQL readiness; optional GenAI configuration status. Returns `503` if model or DB is unavailable. |
| `GET /api/v1/model/info` | Frozen model/version/fingerprints, threshold, and the approved aggregate model-card metrics. |
| `GET /api/v1/dashboard/portfolio?limit=20&offset=0` | Read-only current portfolio aggregates and a bounded priority queue based on each customer's latest prediction. |
| `POST /api/v1/customers` | Create a customer; duplicate external IDs return `409`. |
| `GET /api/v1/customers?limit=50&offset=0` | Deterministically ordered customer page. |
| `GET /api/v1/customers/{customer_id}` | Retrieve by the external customer identifier. |
| `PATCH /api/v1/customers/{customer_id}` | Partially update predictor fields after validating the merged 19-field record. |
| `POST /api/v1/predictions` | Predict and persist for an existing external ID or a supplied customer record. |
| `POST /api/v1/predictions/batch` | Vectorized inference for up to 100 unique customers. |
| `GET /api/v1/predictions?limit=50&offset=0` | Paginated prediction history. |
| `GET /api/v1/predictions/{prediction_id}` | Retrieve one immutable prediction. |
| `GET /api/v1/customers/{customer_id}/predictions` | Paginated customer prediction history. |
| `POST /api/v1/predictions/{prediction_id}/explanation?top_k=5` | Generate or reuse a prediction-bound SHAP explanation. |
| `GET /api/v1/predictions/{prediction_id}/explanation?top_k=5` | Retrieve an existing explanation only; never generates one. |
| `POST /api/v1/predictions/{prediction_id}/recommendation` | Generate/reuse the existing recommendation result; requires an explanation. |
| `GET /api/v1/predictions/{prediction_id}/recommendations?limit=50&offset=0` | Read a bounded recommendation-history page without generation. |

Customer inputs contain exactly the 19 original predictor fields plus
`external_id` where a customer object is accepted. Unknown fields, invalid
categories, inconsistent service categories, nonfinite/negative numeric data,
and invalid partial-update merges are rejected. Customer deletion is not
implemented. Customer updates never rewrite saved prediction snapshots.

Prediction responses contain the calibrated churn probability, predicted
class, frozen threshold, model version, prediction ID, and timestamp. Clients
cannot supply a threshold. The raw XGBoost score is not returned as a calibrated
probability. Batch validation runs before persistence, and successful batches
are persisted atomically: any database failure rolls back the complete batch.
The request is rejected if it exceeds the configured batch size.

## Synthetic requests

These examples use synthetic customer attributes only. Set the API key header
when authentication is enabled:

```bash
export API_BASE=http://127.0.0.1:8000
export API_KEY=replace-with-your-local-service-key
export CUSTOMER_ID="API-DEMO-$(date +%s)"
```

Create a customer:

```bash
curl -sS -X POST "$API_BASE/api/v1/customers" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d "{\"external_id\":\"$CUSTOMER_ID\",\"gender\":\"Female\",\"SeniorCitizen\":0,\"Partner\":\"Yes\",\"Dependents\":\"No\",\"tenure\":12,\"PhoneService\":\"Yes\",\"MultipleLines\":\"No\",\"InternetService\":\"DSL\",\"OnlineSecurity\":\"Yes\",\"OnlineBackup\":\"No\",\"DeviceProtection\":\"No\",\"TechSupport\":\"Yes\",\"StreamingTV\":\"No\",\"StreamingMovies\":\"No\",\"Contract\":\"One year\",\"PaperlessBilling\":\"Yes\",\"PaymentMethod\":\"Electronic check\",\"MonthlyCharges\":55.50,\"TotalCharges\":666.00}"
```

Create a prediction for the stored customer, capture its ID, then generate an
explanation:

```bash
PREDICTION_ID=$(curl -sS -X POST "$API_BASE/api/v1/predictions" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d "{\"customer_id\":\"$CUSTOMER_ID\"}" | python -c 'import json,sys; print(json.load(sys.stdin)["prediction_id"])')

curl -sS -X POST "$API_BASE/api/v1/predictions/$PREDICTION_ID/explanation" \
  -H "X-API-Key: $API_KEY"

# With GOOGLE_API_KEY unset, this returns the labelled rules/fallback outcome.
curl -sS -X POST "$API_BASE/api/v1/predictions/$PREDICTION_ID/recommendation" \
  -H "X-API-Key: $API_KEY"

curl -sS "$API_BASE/api/v1/customers/$CUSTOMER_ID/predictions" \
  -H "X-API-Key: $API_KEY"
curl -sS "$API_BASE/api/v1/predictions/$PREDICTION_ID/recommendations" \
  -H "X-API-Key: $API_KEY"
```

`raw_prediction_margin` and every contribution are in the
`raw_xgboost_margin` output space. The contributions add to the raw margin
within the stored additivity tolerance. The separately reported
`calibrated_churn_probability` is computed by applying the frozen sigmoid
calibrator to the underlying model probability; SHAP contributions are not
probability-point changes.

Batch example (two new synthetic records):

```bash
curl -sS -X POST "$API_BASE/api/v1/predictions/batch" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"customers":[{"customer":{"external_id":"API-BATCH-001","gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":12,"PhoneService":"Yes","MultipleLines":"No","InternetService":"DSL","OnlineSecurity":"Yes","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"Yes","StreamingTV":"No","StreamingMovies":"No","Contract":"One year","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":55.50,"TotalCharges":666.00}},{"customer":{"external_id":"API-BATCH-002","gender":"Male","SeniorCitizen":0,"Partner":"No","Dependents":"No","tenure":3,"PhoneService":"Yes","MultipleLines":"Yes","InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No","StreamingTV":"Yes","StreamingMovies":"Yes","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":89.10,"TotalCharges":267.30}}]}'
```

Recommendation generation is explicit and never runs as part of prediction,
explanation, startup, or health checks. It requires a persisted explanation and
reuses the existing idempotency/regeneration behavior. Its response includes
`generation_source` (`llm`, `rules`, or `fallback`) and the deterministic
rendered recommendation, including approval requirements, evidence, rationale,
prompt, policy, and rendering versions. `NO_ACTION` and labelled `HUMAN_REVIEW` fallbacks remain
visible as fallback/rules output; they must not be represented as Gemini output.
The route does not execute any customer intervention.

The API integration suite passes a mocked structured LLM response through the
existing recommendation service and checks the persisted response and
idempotency. No live Gemini request or quota was used. Gemini-specific
optimization remains deferred. To manually test live generation later,
configure `GOOGLE_API_KEY` and call the endpoint only after the desired
customer/explanation are persisted. With no key, the existing bounded fallback
is retained.

## Errors and operational notes

Errors use a stable shape:

```json
{
  "error_code": "CUSTOMER_NOT_FOUND",
  "message": "Customer was not found",
  "request_id": "a-request-correlation-id"
}
```

Validation errors are `422`; malformed UUIDs are `400`; missing records are
`404`; duplicate/conflicting operations and missing explanation prerequisites
are `409`; unavailable dependencies are `503`; and unexpected failures return
a generic `500`. No stack trace, SQL details, API key, or customer request
payload is returned or logged. Responses and JSON request bodies are bounded;
the default maximum body is 1 MB. List limits and offsets are configurable.

The API uses the existing PostgreSQL schema and transaction helpers. PostgreSQL
must be migrated independently before service startup. Prediction snapshots
are immutable, explanation requests are idempotent for a matching frozen
request, and recommendation history is read-only unless the explicit POST
endpoint is called. No retraining, threshold modification, live held-out data
access, dashboard, monitoring, Docker, or CI/CD work is included in this phase.
