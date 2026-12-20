import argparse
import json
import sys
from pathlib import Path

from pipeline.config import (
    MLFLOW_TRACKING_URI,
    MODEL_VARIANTS,
    REPORTS_DIR,
    RUNS_DIR,
    THRESHOLDS,
)


def check_quality_gate(
    metrics: dict[str, float],
    thresholds: dict[str, float] = THRESHOLDS,
) -> tuple[str, list[dict]]:
    checks = []
    for metric_name, threshold in thresholds.items():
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
    status = "PASS" if all(c["passed"] for c in checks) else "FAIL"
    return status, checks


def validate_variant(
    variant: str | None = None,
    report_path: Path | None = None,
    log_to_mlflow: bool = True,
) -> dict:
    if report_path is not None:
        src = Path(report_path)
    elif variant is not None:
        src = RUNS_DIR / variant / "eval_report.json"
    else:
        raise ValueError("Either 'variant' or 'report_path' must be provided.")

    report = json.loads(src.read_text(encoding="utf-8"))
    resolved_variant = variant or report.get("variant", "unknown")
    status, checks = check_quality_gate(report["metrics"], THRESHOLDS)

    result = {
        "variant": resolved_variant,
        "status": status,
        "mlflow_run_id": report.get("mlflow_run_id"),
        "mlflow_model_uri": report.get("mlflow_model_uri"),
        "checks": checks,
    }

    if log_to_mlflow:
        import mlflow

        run_dir = RUNS_DIR / resolved_variant
        run_dir.mkdir(parents=True, exist_ok=True)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)

        out_path = run_dir / "validation_report.json"
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        (REPORTS_DIR / f"{resolved_variant}_validation_report.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        with mlflow.start_run(run_id=report["mlflow_run_id"]):
            mlflow.set_tag("quality_gate_status", status)
            mlflow.log_metric("quality_gate_passed", 1.0 if status == "PASS" else 0.0)
            mlflow.log_artifact(str(out_path), artifact_path="validation")

    print(f"[validate] Variant: {resolved_variant} -> Quality Gate: {status}")
    for c in checks:
        mark = "OK" if c["passed"] else "BLOCKED"
        print(f"  [{mark}] {c['metric']}: {c['actual']} (threshold >= {c['threshold']})")

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run quality gate validation")
    parser.add_argument("--variant", choices=list(MODEL_VARIANTS.keys()))
    parser.add_argument("--report", type=Path, help="Explicit path to eval_report.json")
    parser.add_argument("--no-mlflow", action="store_true", help="Skip writing to MLflow (for CI)")
    args = parser.parse_args()

    res = validate_variant(
        variant=args.variant,
        report_path=args.report,
        log_to_mlflow=not args.no_mlflow,
    )
    if res["status"] != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
