"""Container-only configuration checks without touching application records."""

import hashlib
import json
import sys

import pytest

from scripts import container_migrate, verify_ci_artifacts


def test_migration_connection_uses_existing_database_url(monkeypatch):
    captured = {}

    def connect(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql+psycopg://migrator:encoded%40secret@db:5432/retention_app",
    )
    monkeypatch.setattr(container_migrate.psycopg, "connect", connect)
    container_migrate._admin_connection()
    assert captured == {
        "host": "db",
        "port": 5432,
        "dbname": "retention_app",
        "user": "migrator",
        "password": "encoded@secret",
        "autocommit": True,
    }


def test_artifact_verifier_model_only_and_tamper(tmp_path, monkeypatch):
    model_dir = tmp_path / "artifacts" / "final_model"
    model_dir.mkdir(parents=True)
    model = model_dir / "predictor.joblib"
    model.write_bytes(b"trusted synthetic bytes")
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    (model_dir / "readiness.json").write_text(
        json.dumps({"model_sha256": digest, "development_sha256": "0" * 64})
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["verify_ci_artifacts.py", "--model-only"])
    verify_ci_artifacts.main()
    model.write_bytes(b"modified bytes")
    with pytest.raises(SystemExit, match="fingerprint mismatch"):
        verify_ci_artifacts.main()
