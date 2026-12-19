import argparse
import json
import sys

import mlflow

from pipeline.config import (
    MLFLOW_TRACKING_URI,
    MODEL_VARIANTS,
    REPORTS_DIR,
    RUNS_DIR,
    THRESHOLDS,
)


def validate_variant(variant: str, report_path=None) -> dict:
    run_dir = RUNS_DIR / variant
    src = report_path or (run_dir / "eval_report.json")
    report = json.loads(src.read_text(encoding="utf-8"))
    metrics = report["metrics"]

    checks = []
    for metric_name, threshold in THRESHOLDS.items():
        actual = float(metrics[metric_name])
        passed = actual >= threshold
        checks.append(
            {
                "metric": metric_name,
                "actual": actual,
                "threshold": threshold,
                "passed": passed,
            }
        )

    all_passed = all(c["passed"] for c in checks)
    status = "PASS" if all_passed else "FAIL"

    result = {
        "variant": variant,
        "status": status,
        "mlflow_run_id": report["mlflow_run_id"],
        "mlflow_model_uri": report["mlflow_model_uri"],
        "checks": checks,
    }

    run_dir.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = run_dir / "validation_report.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (REPORTS_DIR / f"{variant}_validation_report.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Фиксируем вердикт Quality Gate в том же MLflow run
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    with mlflow.start_run(run_id=report["mlflow_run_id"]):
        mlflow.set_tag("quality_gate_status", status)
        mlflow.log_metric("quality_gate_passed", 1.0 if all_passed else 0.0)
        mlflow.log_artifact(str(out_path), artifact_path="validation")

    print(f"[validate] Variant: {variant} -> Quality Gate: {status}")
    for c in checks:
        mark = "OK" if c["passed"] else "BLOCKED"
        print(f"  [{mark}] {c['metric']}: {c['actual']} (threshold >= {c['threshold']})")

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run quality gate validation")
    parser.add_argument("--variant", required=True, choices=list(MODEL_VARIANTS.keys()))
    args = parser.parse_args()
    res = validate_variant(args.variant)
    if res["status"] != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()