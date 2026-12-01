"""Run with python -m retention.monitoring."""

import argparse
import json
from datetime import UTC, datetime, timedelta

from dotenv import load_dotenv

from retention.database.connection import create_database_engine, make_session_factory
from retention.database.inference import FROZEN_THRESHOLD
from retention.monitoring.config import MonitoringConfig
from retention.monitoring.current import collect_current
from retention.monitoring.drift import calculate_drift
from retention.monitoring.operational import summarize_requests
from retention.monitoring.reference import prepare_reference
from retention.monitoring.report import build_summary, save_summary


def _demo(reference, kind, minimum):
    current = (
        reference.sample(
            n=max(minimum, 300),
            replace=len(reference) < max(minimum, 300),
            random_state=42,
        )
        .reset_index(drop=True)
        .copy()
    )
    if kind == "shifted":
        current["tenure"] = (current["tenure"] + 30).clip(upper=72)
        current["Contract"] = "Month-to-month"
        current["MonthlyCharges"] = current["MonthlyCharges"] + 30
        current["InternetService"] = "Fiber optic"
    from retention.database.inference import frozen_predictor

    current["churn_probability"] = (
        frozen_predictor()
        .predict(current.drop(columns="churn_probability"))["churn_probability"]
        .to_numpy()
    )
    current["predicted_churn"] = (
        current["churn_probability"] >= FROZEN_THRESHOLD
    ).astype(int)
    return current


def log_mlflow(summary, path, html_path):
    try:
        import mlflow

        mlflow.set_experiment("customer-retention-monitoring")
        with mlflow.start_run(
            run_name="synthetic-monitoring"
            if summary["synthetic"]
            else "inference-monitoring"
        ) as run:
            mlflow.set_tags(
                {
                    "monitoring.synthetic": str(summary["synthetic"]).lower(),
                    "monitoring.policy_version": summary["policy_version"],
                    "monitoring.model_version": "1",
                    "monitoring.reference_sha256": summary["reference"][
                        "dataset_sha256"
                    ],
                    "monitoring.window_start": summary["window"]["start"],
                    "monitoring.window_end": summary["window"]["end"],
                }
            )
            metrics = {
                "unique_customers": summary["current"]["unique_customers"],
                "prediction_events": summary["current"]["total_prediction_events"],
            }
            if summary["feature_drift"]["drifted_feature_pct"] is not None:
                metrics["drifted_feature_pct"] = summary["feature_drift"][
                    "drifted_feature_pct"
                ]
            if summary["prediction"]["psi"] is not None:
                metrics["prediction_psi"] = summary["prediction"]["psi"]
            if summary["operational"]["prediction"]["p95_ms"] is not None:
                metrics["prediction_p95_ms"] = summary["operational"]["prediction"][
                    "p95_ms"
                ]
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(path), artifact_path="monitoring")
            if html_path.exists():
                mlflow.log_artifact(str(html_path), artifact_path="monitoring")
            return run.info.run_id
    except Exception as exc:
        print(f"MLflow logging unavailable: {type(exc).__name__}: {exc}")
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate a frozen-model monitoring report"
    )
    parser.add_argument("--config", default="configs/monitoring.yaml")
    parser.add_argument("--demo", choices=("stable", "shifted"))
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args(argv)
    load_dotenv(override=False)
    config = MonitoringConfig.load(args.config)
    now = datetime.now(UTC)
    reference, metadata = prepare_reference(config.report_dir)
    if args.demo:
        current = _demo(reference, args.demo, config.min_unique_customers)
        counts = {
            "window_start": (now - timedelta(days=config.window_days)).isoformat(),
            "window_end": now.isoformat(),
            "total_prediction_events": len(current),
            "scanned_events": len(current),
            "unique_customers": len(current),
            "incompatible_events": 0,
            "invalid_events": 0,
            "truncated": False,
        }
    else:
        engine = create_database_engine()
        try:
            with make_session_factory(engine)() as session:
                current, counts = collect_current(
                    session,
                    now=now,
                    window_days=config.window_days,
                    max_events=config.max_events,
                    fingerprint=metadata["model_fingerprint"],
                )
        finally:
            engine.dispose()
    features, stats, snapshot = (
        calculate_drift(reference, current, config)
        if len(current) >= config.min_unique_customers and not counts["truncated"]
        else (
            [],
            {
                "eligible_features": 0,
                "untested_features": 19,
                "drifted_features": 0,
                "drifted_feature_pct": None,
            },
            None,
        )
    )
    summary = build_summary(
        reference,
        current,
        metadata,
        counts,
        features,
        stats,
        summarize_requests(
            since=now - timedelta(days=config.window_days),
            events=[] if args.demo else None,
        ),
        config,
        synthetic=bool(args.demo),
    )
    path = save_summary(summary, config.report_dir, snapshot)
    run_id = (
        None if args.no_mlflow else log_mlflow(summary, path, path.with_suffix(".html"))
    )
    print(
        json.dumps(
            {
                "state": summary["state"],
                "summary": str(path),
                "html": str(path.with_suffix(".html"))
                if snapshot is not None
                else None,
                "mlflow_run_id": run_id,
            }
        )
    )


if __name__ == "__main__":
    main()
