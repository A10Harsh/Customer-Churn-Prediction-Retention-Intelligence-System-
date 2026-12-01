# Model monitoring (Phase 12)

Run `PYTHONPATH=src .venv/bin/python -m retention.monitoring` from the repository root. The CLI loads `.env`, reads PostgreSQL prediction history without writing to it, creates local JSON and Evidently HTML reports in `reports/generated/monitoring/`, and logs a sanitized run in MLflow experiment `customer-retention-monitoring`. Use `--demo stable` or `--demo shifted` for clearly marked synthetic checks, or `--no-mlflow` to omit MLflow. The dashboard and monitoring API only read previously generated real reports; they do not run the job. Schedule the CLI externally if recurring monitoring is needed.

## Reference and provenance

The reference is the frozen 5,634-row development partition only. Its SHA256 and row count must match `artifacts/final_model/readiness.json`; the frozen predictor configuration fingerprint must match too. Only the 19 original predictors are loaded. `customerID` and `Churn` are never read into the reference frame. The CLI scores these features with the frozen sigmoid-calibrated model and stores a derived feature/probability parquet and fingerprint metadata. These scores are **in-sample reference scores**, not unbiased performance estimates. The held-out partition is not accessed, and no model is retrained, recalibrated, or promoted.

Current data comes from the immutable `Prediction.predictor_snapshot`, stored calibrated probability, and stored predicted class. The window is UTC and defaults to 30 days. Matching model name, version 1, and configuration fingerprint are required. Events are counted separately; the latest valid matching prediction per customer forms the drift sample. Invalid and incompatible events are reported and excluded. The scan is capped at 100,000 events; truncation prevents drift conclusions. At least 100 unique customers are required. The default policy lives in `configs/monitoring.yaml`.

## Methods and decisions

Evidently `ValueDrift` applies a two-sample KS test to each numerical predictor and chi-square test to each categorical predictor. Each test uses a 0.05 p-value cutoff. Untestable features are excluded from the drifted-feature percentage denominator and reported separately. In particular, a new unseen category is marked untested statistically and is still visible in categorical PSI. A 20% drifted-feature share warns; 50% is critical. These thresholds are initial policies, not validated production SLAs.

PSI uses fixed reference decile bins for numerical features and reference/current category union for categorical features. Duplicated quantiles collapse into fewer bins, end bins include out-of-range values, and epsilon smoothing (1e-6) is applied to counts before normalizing. PSI is computed for each original feature and calibrated probability. PSI below 0.10 is normal, 0.10 through 0.25 warns, and above 0.25 is critical. PSI cutoffs are distance policies, separate from Evidently p-value cutoffs. Probability mean and 5th/50th/95th percentiles, a 10-bin comparison, and predicted high-risk percentage use the frozen threshold `0.3304499866713542`. Predicted high-risk share is not observed churn.

A sample below 100 unique customers or a truncated scan yields `INSUFFICIENT_DATA`, even when other alerts exist. With sufficient data, the highest alert severity determines `HEALTHY`, `WARNING`, or `CRITICAL`. Persisted invalid records are critical; incompatible provenance warns. Alerts include source, metric, observed value, threshold, and investigation hint. Statistical drift is evidence of distribution change, not proof of causality or model degradation.

No matched post-prediction churn outcomes exist, so live ROC-AUC, precision, recall, F1, average precision, and calibration are unavailable. The existing approved held-out evaluation remains unchanged. Future outcome evaluation would require matched customer/prediction IDs, outcome observation time, a completed label window, and enough positive and negative examples; it is outside this phase.

## Operations and API

The existing FastAPI middleware records only UTC time, endpoint group, HTTP status, and latency to a bounded 5,000-event local JSONL file. It does not store payloads, request IDs, or customer IDs. Health checks are excluded. POST prediction and batch inference requests are separated from other routes. Successful (2xx/3xx), client-error (4xx), and server-error (5xx) counts are separate. p50/p95/p99 are reported only after 20 observations. Prediction p95 warning/critical cutoffs are 200/500 ms; 5xx warning/critical cutoffs are 1/5%. This file is local to the host and bounded, so restarts preserve the file but multiple hosts do not aggregate. Concurrent workers on the same host use file locks. Report generation reads the file; an unavailable file yields no operational observations.

Authenticated read-only endpoints are `GET /api/v1/monitoring/status`, `/latest`, and `/history?limit=20&offset=0`. They serve sanitized real JSON reports only, never synthetic reports, source paths, snapshots, or customer identifiers. The Streamlit **Model Monitoring** page uses these endpoints exclusively. Missing reports return an availability state.

## Investigation

Confirm sufficient sample size and matching model provenance first. Review invalid snapshots and incompatible versions, then inspect drifted feature distributions and PSI, particularly Contract, tenure, and InternetService. Compare prediction probability movement and operational errors with deployment or upstream data changes. Recheck with a later complete window before inferring a sustained change. No alert automatically triggers retraining, promotion, or customer action.
