import argparse
import json
import shutil
import sys
from datetime import datetime, timezone

from mlflow import MlflowClient

from pipeline.config import MLFLOW_MODEL_NAME, MLFLOW_TRACKING_URI, PUBLISHED_DIR


def rollback_to_version(target_version: str, update_mlflow: bool = True) -> dict:
    release_dir = PUBLISHED_DIR / "releases" / target_version
    active_dir = PUBLISHED_DIR / "active"

    if not (release_dir / "model.joblib").exists() or not (release_dir / "metadata.json").exists():
        print(f"[rollback] ERROR: release '{target_version}' not found in {release_dir}")
        sys.exit(1)

    active_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(release_dir / "model.joblib", active_dir / "model.joblib")

    metadata = json.loads((release_dir / "metadata.json").read_text(encoding="utf-8"))
    metadata["rolled_back_at_utc"] = datetime.now(timezone.utc).isoformat()
    (active_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if update_mlflow and metadata.get("mlflow_model_version"):
        try:
            client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
            client.set_registered_model_alias(
                MLFLOW_MODEL_NAME, "champion", str(metadata["mlflow_model_version"])
            )
            print(
                f"[rollback] MLflow Registry alias 'champion' -> "
                f"{MLFLOW_MODEL_NAME} v{metadata['mlflow_model_version']}"
            )
        except Exception as exc:
            print(f"[rollback] Warning: MLflow alias update skipped ({exc})")

    print(f"[rollback] SUCCESS: active release switched to {target_version}")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Rollback active published model to a previous release")
    parser.add_argument("--to-version", required=True, help="Target release version, e.g. v1.0.0")
    parser.add_argument("--skip-mlflow", action="store_true", help="Skip updating MLflow Registry alias")
    args = parser.parse_args()
    rollback_to_version(args.to_version, update_mlflow=not args.skip_mlflow)


if __name__ == "__main__":
    main()