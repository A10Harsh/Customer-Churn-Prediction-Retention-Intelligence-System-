"""Verified, feature-only development reference for the frozen model."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from retention.database.inference import frozen_predictor
from retention.database.validation import COLUMNS, NUMERIC


def prepare_reference(
    output_dir: Path,
    *,
    source: Path = Path("data/processed/development.parquet"),
    readiness_path: Path = Path("artifacts/final_model/readiness.json"),
    predictor=None,
):
    readiness = json.loads(readiness_path.read_text(encoding="utf-8"))
    fingerprint = hashlib.sha256(source.read_bytes()).hexdigest()
    if fingerprint != readiness["development_sha256"]:
        raise ValueError("Frozen development partition fingerprint mismatch")
    artifact = Path("artifacts/final_model/predictor.joblib")
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != readiness["model_sha256"]:
        raise ValueError("Frozen model artifact fingerprint mismatch")
    model = predictor or frozen_predictor()
    if model.metadata.get("configuration_sha256") != readiness["configuration_sha256"]:
        raise ValueError("Frozen model configuration fingerprint mismatch")
    frame = pd.read_parquet(source, columns=list(COLUMNS)).loc[:, list(COLUMNS)]
    if len(frame) != readiness["development_rows"] or frame.isna().any().any():
        raise ValueError("Development reference row count or completeness mismatch")
    for name in NUMERIC:
        frame[name] = pd.to_numeric(frame[name], errors="raise")
    output_dir.mkdir(parents=True, exist_ok=True)
    derived = frame.copy()
    derived["churn_probability"] = model.predict(frame)["churn_probability"].to_numpy()
    data_path = output_dir / "reference.parquet"
    derived.to_parquet(data_path, index=False)
    metadata = {
        "source": "frozen_development_partition",
        "scores": "in_sample_calibrated_reference_not_performance_estimate",
        "dataset_sha256": fingerprint,
        "model_fingerprint": readiness["configuration_sha256"],
        "model_artifact_sha256": readiness["model_sha256"],
        "reference_rows": len(frame),
        "created_at": datetime.now(UTC).isoformat(),
        "derived_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
    }
    (output_dir / "reference_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return derived, metadata
