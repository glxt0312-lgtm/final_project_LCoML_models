import argparse
import json
import shutil
import sys
from datetime import datetime, timezone

import mlflow
from mlflow import MlflowClient

from pipeline.config import (
    MLFLOW_MODEL_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_VARIANTS,
    PUBLISHED_DIR,
    RUNS_DIR,
)


def publish_variant(variant: str, release_version: str) -> dict:
    run_dir = RUNS_DIR / variant
    val_path = run_dir / "validation_report.json"
    eval_path = run_dir / "eval_report.json"

    if not val_path.exists():
        print(f"[publish] BLOCKED: validation report not found at {val_path}")
        sys.exit(1)

    validation = json.loads(val_path.read_text(encoding="utf-8"))
    if validation["status"] != "PASS":
        print(
            f"[publish] BLOCKED: variant '{variant}' did not pass Quality Gate "
            f"(status={validation['status']}). Release aborted."
        )
        sys.exit(1)

    eval_report = json.loads(eval_path.read_text(encoding="utf-8"))

    # 1. Регистрация модели в MLflow Model Registry
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mv = mlflow.register_model(
        model_uri=validation["mlflow_model_uri"],
        name=MLFLOW_MODEL_NAME,
    )
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    client.set_registered_model_alias(MLFLOW_MODEL_NAME, "champion", mv.version)
    client.set_model_version_tag(MLFLOW_MODEL_NAME, mv.version, "release_version", release_version)
    client.set_model_version_tag(MLFLOW_MODEL_NAME, mv.version, "variant", variant)

    # 2. Публикация релиза в версионную директорию и обновление active/
    release_dir = PUBLISHED_DIR / "releases" / release_version
    active_dir = PUBLISHED_DIR / "active"
    release_dir.mkdir(parents=True, exist_ok=True)
    active_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "release_version": release_version,
        "variant": variant,
        "published_at_utc": datetime.now(timezone.utc).isoformat(),
        "mlflow_model_name": MLFLOW_MODEL_NAME,
        "mlflow_model_version": str(mv.version),
        "mlflow_alias": "champion",
        "mlflow_run_id": eval_report["mlflow_run_id"],
        "lineage": eval_report["lineage"],
        "metrics": eval_report["metrics"],
    }

    for target_dir in (release_dir, active_dir):
        shutil.copy2(run_dir / "model.joblib", target_dir / "model.joblib")
        (target_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    print(
        f"[publish] SUCCESS: published '{variant}' as {release_version} "
        f"(MLflow Registry: {MLFLOW_MODEL_NAME} v{mv.version}, alias=champion)"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish validated model to Registry and release folder")
    parser.add_argument("--variant", required=True, choices=list(MODEL_VARIANTS.keys()))
    parser.add_argument("--release-version", default="v1.0.0")
    args = parser.parse_args()
    publish_variant(args.variant, args.release_version)


if __name__ == "__main__":
    main()