"""Fail closed on missing or changed trusted runtime and development artifacts."""

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(Path("artifacts/final_model/readiness.json").read_text())
    targets = [("model_sha256", "artifacts/final_model/predictor.joblib")]
    if not args.model_only:
        targets.append(("development_sha256", "data/processed/development.parquet"))
    for key, name in targets:
        path = Path(name)
        if not path.is_file():
            raise SystemExit(f"Required trusted artifact is missing: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[key]:
            raise SystemExit(f"Trusted artifact fingerprint mismatch: {name}")
    print("Trusted artifact fingerprints match readiness")


if __name__ == "__main__":
    main()
