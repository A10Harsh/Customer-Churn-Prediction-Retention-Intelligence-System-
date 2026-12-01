# Customer Retention Intelligence dashboard

The Streamlit dashboard in `app/` reads and writes application data only through
the versioned FastAPI service. It never imports the predictor, SHAP explainer,
SQLAlchemy repositories, or customer tables. Plotly renders saved model outputs;
the browser does not recompute predictions or explanations.

## Install and start

Use Python 3.11 and the project environment:

```bash
python -m pip install -e ".[dev,dashboard]"
python -m retention.api
```

In a second terminal, from the repository root:

```bash
streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

FastAPI defaults to `http://127.0.0.1:8000`. Configure the dashboard through
environment variables or Streamlit secrets:

| Setting | Default | Purpose |
| --- | --- | --- |
| `DASHBOARD_API_URL` | `http://127.0.0.1:8000` | FastAPI origin, without `/api/v1`. |
| `DASHBOARD_API_KEY` | unset | Sent only as `X-API-Key` to FastAPI. Required when API authentication is enabled. |
| `DASHBOARD_TIMEOUT_SECONDS` | `10` | Per-request HTTPX timeout, bounded to 1–60 seconds. |
| `DASHBOARD_ENABLE_RECOMMENDATIONS` | `false` | Project-owner switch for the explicit manual generation form. |

Do not commit secrets. The dashboard does not show or log the API key. No Gemini
credential is needed for the core dashboard. Recommendation history remains
read-only until the project owner deliberately enables generation. Even then,
the user must submit its confirmation form. The dashboard does not execute any
customer intervention. Gemini-specific development and testing remain deferred.

## Pages

- **Executive Overview:** current portfolio KPIs, five Plotly group charts,
  prediction coverage, and a paginated priority queue.
- **Customer Explorer:** deterministic customer pages, exact-ID lookup,
  page-level contract/tenure/risk filters, and explicit create/update forms.
- **Churn Prediction:** existing-customer or new-customer scoring, a calibrated
  probability gauge with the frozen threshold, and validated CSV batch scoring.
- **Risk Explainability:** explicit retrieval or generation of a saved
  prediction's SHAP explanation, raw-margin waterfall, ranking, and factor lists.
- **Retention Actions:** read-only recommendation history with source,
  evidence, rationale, approval requirement, and version metadata.
- **Model Performance:** approved aggregate metrics from `/model/info`, model
  version, calibration method, threshold, and limitations.

Selected customer and prediction IDs persist in the current Streamlit session.
Forms prevent writes on reruns, and identical submissions are suppressed for a
short window. Read responses are cached only in that user's session for up to
15 seconds and invalidated after a successful mutation. Customer pages use a
bounded 50-row API request; the priority queue uses 20 rows. The customer
filters apply to the displayed page; exact-ID lookup searches the full database.

## KPI definitions

The read-only `/api/v1/dashboard/portfolio` endpoint selects the **latest saved
prediction per customer** by prediction timestamp and ID. It calculates the
following across that current set in PostgreSQL, then returns a bounded queue:

| KPI | Definition |
| --- | --- |
| Total customers | Count of saved customer records, including unscored ones. |
| Unique customers scored | Customers with at least one saved prediction. |
| Prediction coverage | Unique customers scored ÷ total customers. |
| High-risk customers | Latest prediction class equals 1 at the frozen threshold. |
| Predicted high-risk share | High-risk customers ÷ unique customers scored. |
| Average calibrated probability | Mean latest calibrated churn probability among scored customers. |
| High-risk monthly charges exposure | Sum of current monthly charges for high-risk customers. No currency is assumed. |

These are model-based risk measures, **not** observed churn or realized revenue
loss. Repeated historical predictions do not increase unique-customer counts.
The distribution and segment charts also use one latest prediction per scored
customer. The priority queue is ordered by calibrated probability descending,
then customer ID. A customer without a prediction contributes to total
customers but not risk metrics. Empty databases show empty states rather than
fabricated values.

## Prediction and CSV workflow

Individual scoring accepts an existing customer ID or a new full customer
record with the 19 original predictors. Customer ID is not a model feature.
The probability is sigmoid-calibrated; the class uses the frozen threshold
`0.3304499866713542`. It is a risk estimate, not certainty.

Download the synthetic CSV template on the Churn Prediction page. A batch file
must be at most 1 MB and contain 1–100 rows with exactly `external_id` plus the
19 predictor columns. Target labels and unknown columns are rejected. Every
row is validated before the API call, and all row errors are shown instead of
dropping records. The API uses vectorized inference and persists the entire
batch atomically: either all records are saved or none are. Results can be
downloaded as CSV. Synthetic data is recommended for local verification;
customer records are sent only to the configured FastAPI service.

## Explanation and recommendations

The Risk Explainability page uses a persisted prediction ID and its immutable
predictor snapshot. `GET` retrieves a matching saved explanation; the POST
action generates or reuses one only when clicked. The waterfall starts at the
SHAP base value, adds each original-feature contribution, and ends at the raw
XGBoost margin. These values are **raw log-odds**, not calibrated probability
points and not causal effects. The calibrated probability is displayed
separately.

Retention Actions loads only existing recommendation history by default.
`rules`, `llm`, and `fallback` sources have explicit labels. A missing saved
explanation is a prerequisite error for manual generation. The dashboard does
not call recommendation generation on page load, during tests, or during local
verification. Approval requirements in the recommendation remain visible;
the dashboard does not carry out the action.

The Model Performance page displays ROC-AUC, average precision, precision,
recall, F1, and the threshold only when present in approved API metadata.
The current API does not expose approved confusion-matrix counts, ROC/PR curve
points, or an evaluation sample size, so the page does not invent or recompute
them. Model performance can shift as the customer population changes.

## Troubleshooting

If FastAPI is unavailable, the sidebar shows an unavailable state and each
page displays a safe connection error. A `401` indicates the dashboard API key
is missing or invalid. Validation, missing-record, conflict, and dependency
errors include safe API messages and request IDs when provided. The dashboard
never displays server stack traces or database connection details.
