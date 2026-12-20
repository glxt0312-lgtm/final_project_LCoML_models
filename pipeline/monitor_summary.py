import json
from collections import Counter
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

EVAL_PATH = Path("eval/eval_cases.jsonl")
LOGS_OUT = Path("artifacts/reports/sample_service_logs.jsonl")
SUMMARY_OUT = Path("artifacts/reports/monitoring_summary.json")


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 3)


def run_monitoring_batch() -> dict:
    LOGS_OUT.parent.mkdir(parents=True, exist_ok=True)
    if LOGS_OUT.exists():
        LOGS_OUT.unlink()

    settings = Settings(log_file=str(LOGS_OUT))
    app = create_app(settings=settings)

    cases = [
        json.loads(line)
        for line in EVAL_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    valid_cases = [c for c in cases if c["expected_status"] == "ok"][:6]
    invalid_cases = [c for c in cases if c["expected_status"] == "validation_error"]

    with TestClient(app) as client:
        client.get("/health")
        client.get("/version")

        # 6 валидных запросов (normal + edge)
        for c in valid_cases:
            client.post("/predict", json=c["input"])

        # 4 невалидных запроса (включая SQL-инъекцию и неполный JSON)
        for c in invalid_cases:
            client.post("/predict", json=c["input"])

        # Пустой запрос (400)
        client.post("/predict", content=b"", headers={"Content-Type": "application/json"})

        # Слишком большой payload > 4096 байт (413)
        oversized = {**valid_cases[0]["input"], "extra_padding": "A" * 5000}
        client.post("/predict", json=oversized)

    log_records = [
        json.loads(line)
        for line in LOGS_OUT.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    predict_logs = [r for r in log_records if r["path"] == "/predict"]
    ok_predicts = [r for r in predict_logs if r["status_code"] == 200]
    err_predicts = [r for r in predict_logs if r["status_code"] >= 400]

    latencies_all = [float(r["latency_ms"]) for r in predict_logs]
    latencies_ok = [float(r["latency_ms"]) for r in ok_predicts]
    status_counts = dict(sorted(Counter(str(r["status_code"]) for r in predict_logs).items()))
    risk_counts = dict(Counter(r.get("risk_label", "unknown") for r in ok_predicts))

    summary = {
        "model_version": ok_predicts[0]["model_version"] if ok_predicts else "unknown",
        "total_logged_requests": len(log_records),
        "predict_requests_total": len(predict_logs),
        "predict_success_count": len(ok_predicts),
        "predict_client_error_count": len(err_predicts),
        "predict_client_error_rate": round(len(err_predicts) / len(predict_logs), 4),
        "status_code_breakdown": status_counts,
        "risk_label_distribution": risk_counts,
        "high_risk_share": round(
            risk_counts.get("high_risk", 0) / len(ok_predicts), 4
        ) if ok_predicts else 0.0,
        "latency_ms_all_predict": {
            "min": round(min(latencies_all), 3),
            "avg": round(sum(latencies_all) / len(latencies_all), 3),
            "p95": percentile(latencies_all, 95),
            "max": round(max(latencies_all), 3),
        },
        "latency_ms_successful_predict": {
            "min": round(min(latencies_ok), 3),
            "avg": round(sum(latencies_ok) / len(latencies_ok), 3),
            "p95": percentile(latencies_ok, 95),
            "max": round(max(latencies_ok), 3),
        },
        "sample_logs_file": str(LOGS_OUT),
    }

    SUMMARY_OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    run_monitoring_batch()