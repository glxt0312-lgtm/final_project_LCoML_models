import argparse
import hashlib
import inspect
import json
import platform
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import sklearn
from pydantic import ValidationError
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.schemas import CreditApplication
from pipeline.config import (
    ALL_FEATURES,
    CAT_FEATURES,
    DATA_DIR,
    EVAL_PATH,
    EVAL_VERSION,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_VARIANTS,
    NUM_FEATURES,
    RANDOM_SEED,
    REPORTS_DIR,
    RUNS_DIR,
)


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_pipeline(variant_cfg: dict) -> Pipeline:
    transformers = [("num", StandardScaler(), NUM_FEATURES)]
    if variant_cfg["use_categorical"]:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES)
        )

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    clf = LogisticRegression(**variant_cfg["params"])
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])


def log_sklearn_model_compat(model: Pipeline, input_example: pd.DataFrame):
    sig = inspect.signature(mlflow.sklearn.log_model)
    if "name" in sig.parameters:
        return mlflow.sklearn.log_model(
            sk_model=model, name="model", input_example=input_example
        )
    return mlflow.sklearn.log_model(
        sk_model=model, artifact_path="model", input_example=input_example
    )


def evaluate_variant(variant: str) -> dict:
    if variant not in MODEL_VARIANTS:
        raise ValueError(f"Unknown variant '{variant}'. Choose from {list(MODEL_VARIANTS)}")

    cfg = MODEL_VARIANTS[variant]
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    manifest = json.loads((DATA_DIR / "data_manifest.json").read_text(encoding="utf-8"))

    X_train, y_train = train_df[ALL_FEATURES], train_df["target"]
    X_test, y_test = test_df[ALL_FEATURES], test_df["target"]

    # 1. Обучение модели
    model = build_pipeline(cfg)
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time_ms = round((time.perf_counter() - t0) * 1000, 2)

    # 2. Оценка на отложенном test.csv (200 строк)
    t1 = time.perf_counter()
    test_preds = model.predict(X_test)
    test_probs = model.predict_proba(X_test)[:, 1]
    test_latency_ms = round((time.perf_counter() - t1) * 1000 / len(X_test), 4)

    cm = confusion_matrix(y_test, test_preds).tolist()
    metrics = {
        "test_accuracy": round(float(accuracy_score(y_test, test_preds)), 4),
        "test_f1_macro": round(float(f1_score(y_test, test_preds, average="macro")), 4),
        "test_precision_high_risk": round(float(precision_score(y_test, test_preds, zero_division=0)), 4),
        "test_recall_high_risk": round(float(recall_score(y_test, test_preds, zero_division=0)), 4),
        "train_time_ms": train_time_ms,
        "avg_inference_ms": test_latency_ms,
    }

    # 3. Оценка на версионированном eval/eval_cases.jsonl (18 кейсов)
    eval_cases = [
        json.loads(line)
        for line in EVAL_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    valid_y_true, valid_y_pred = [], []
    invalid_total, invalid_rejected = 0, 0
    eval_details = []
    misclassified = []

    for case in eval_cases:
        if case["expected_status"] == "validation_error":
            invalid_total += 1
            try:
                CreditApplication.model_validate(case["input"])
                rejected = False
                err_msg = None
            except ValidationError as exc:
                rejected = True
                invalid_rejected += 1
                err_msg = exc.errors()[0]["msg"]
            eval_details.append(
                {
                    "id": case["id"],
                    "category": case["category"],
                    "expected_status": "validation_error",
                    "rejected": rejected,
                    "error": err_msg,
                }
            )
            continue

        validated = CreditApplication.model_validate(case["input"])
        row_df = pd.DataFrame([validated.model_dump()])
        pred = int(model.predict(row_df)[0])
        prob = round(float(model.predict_proba(row_df)[0][1]), 4)
        expected = int(case["expected_label"])

        valid_y_true.append(expected)
        valid_y_pred.append(pred)

        record = {
            "id": case["id"],
            "category": case["category"],
            "expected_label": expected,
            "predicted_label": pred,
            "high_risk_prob": prob,
            "correct": pred == expected,
            "note": case["note"],
            "input": case["input"],
        }
        eval_details.append(record)
        if pred != expected:
            misclassified.append(record)

    metrics["eval_accuracy"] = round(float(accuracy_score(valid_y_true, valid_y_pred)), 4)
    metrics["eval_f1_macro"] = round(float(f1_score(valid_y_true, valid_y_pred, average="macro")), 4)
    metrics["eval_recall_high_risk"] = round(
        float(recall_score(valid_y_true, valid_y_pred, zero_division=0)), 4
    )
    metrics["invalid_rejected_rate"] = round(
        invalid_rejected / invalid_total if invalid_total else 1.0, 4
    )

    # 4. Сохранение локальных артефактов шага
    run_dir = RUNS_DIR / variant
    run_dir.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    model_path = run_dir / "model.joblib"
    joblib.dump(model, model_path)

    git_commit = get_git_commit()
    eval_sha = sha256_file(EVAL_PATH)

    # Пример структурированного лога запроса для MLflow (требование раздела 6)
    sample_case = eval_details[0]
    sample_trace = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "request_id": str(uuid.uuid4()),
        "variant": variant,
        "feature_version": cfg["feature_version"],
        "git_commit": git_commit,
        "case_id": sample_case["id"],
        "predicted_label": sample_case["predicted_label"],
        "high_risk_prob": sample_case["high_risk_prob"],
        "latency_ms": test_latency_ms,
        "status": "ok",
    }

    # 5. Логирование в MLflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run(run_name=f"{variant}-{git_commit}") as run:
        mlflow.log_params(
            {
                "variant": variant,
                "feature_version": cfg["feature_version"],
                "use_categorical": cfg["use_categorical"],
                "seed": RANDOM_SEED,
                **{f"clf_{k}": str(v) for k, v in cfg["params"].items()},
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.set_tags(
            {
                "git_commit": git_commit,
                "python_version": platform.python_version(),
                "sklearn_version": sklearn.__version__,
                "dataset": manifest["dataset"],
                "dataset_raw_sha256": manifest["sha256"]["raw"],
                "eval_version": EVAL_VERSION,
                "eval_sha256": eval_sha,
                "description": cfg["description"],
            }
        )

        model_info = log_sklearn_model_compat(model, X_train.head(2))

        report = {
            "variant": variant,
            "description": cfg["description"],
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "mlflow_experiment": MLFLOW_EXPERIMENT_NAME,
            "mlflow_run_id": run.info.run_id,
            "mlflow_model_uri": model_info.model_uri,
            "lineage": {
                "git_commit": git_commit,
                "python_version": platform.python_version(),
                "sklearn_version": sklearn.__version__,
                "dataset": manifest["dataset"],
                "dataset_raw_sha256": manifest["sha256"]["raw"],
                "train_sha256": manifest["sha256"]["train"],
                "test_sha256": manifest["sha256"]["test"],
                "eval_version": EVAL_VERSION,
                "eval_sha256": eval_sha,
                "feature_version": cfg["feature_version"],
                "params": cfg["params"],
            },
            "metrics": metrics,
            "test_confusion_matrix": {
                "labels": ["low_risk (0)", "high_risk (1)"],
                "matrix": cm,
            },
            "eval_errors_count": len(misclassified),
            "eval_errors": misclassified,
            "model_local_path": str(model_path),
        }

        report_path = run_dir / "eval_report.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        (REPORTS_DIR / f"{variant}_eval_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        trace_path = run_dir / "sample_request_log.json"
        trace_path.write_text(json.dumps(sample_trace, indent=2, ensure_ascii=False), encoding="utf-8")

        mlflow.log_artifact(str(report_path), artifact_path="evaluation")
        mlflow.log_artifact(str(trace_path), artifact_path="traces")

    print(f"[evaluate] Variant: {variant} | MLflow run_id: {report['mlflow_run_id']}")
    for k, v in metrics.items():
        print(f"  - {k}: {v}")
    print(f"[evaluate] Misclassified eval cases: {len(misclassified)} / {len(valid_y_true)}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate a model variant")
    parser.add_argument("--variant", required=True, choices=list(MODEL_VARIANTS.keys()))
    args = parser.parse_args()
    evaluate_variant(args.variant)


if __name__ == "__main__":
    main()