import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.schemas import CreditApplication
from pipeline.validate import check_quality_gate, validate_variant

EVAL_PATH = Path("eval/eval_cases.jsonl")
REPORTS_DIR = Path("artifacts/reports")


def test_quality_gate_pass_and_fail_rules():
    good_metrics = {
        "test_f1_macro": 0.70,
        "test_recall_high_risk": 0.75,
        "eval_f1_macro": 0.72,
        "invalid_rejected_rate": 1.0,
    }
    status_ok, checks_ok = check_quality_gate(good_metrics)
    assert status_ok == "PASS"
    assert all(c["passed"] for c in checks_ok)

    bad_metrics = {
        "test_f1_macro": 0.57,
        "test_recall_high_risk": 0.20,
        "eval_f1_macro": 0.48,
        "invalid_rejected_rate": 1.0,
    }
    status_fail, checks_fail = check_quality_gate(bad_metrics)
    assert status_fail == "FAIL"
    assert any(not c["passed"] for c in checks_fail)


def test_saved_reports_baseline_blocked_and_candidate_passes():
    baseline_res = validate_variant(
        report_path=REPORTS_DIR / "baseline_eval_report.json",
        log_to_mlflow=False,
    )
    assert baseline_res["status"] == "FAIL"

    candidate_res = validate_variant(
        report_path=REPORTS_DIR / "candidate_eval_report.json",
        log_to_mlflow=False,
    )
    assert candidate_res["status"] == "PASS"


def test_eval_set_integrity_and_schema_validation():
    cases = [
        json.loads(line)
        for line in EVAL_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert 8 <= len(cases) <= 20

    categories = {c["category"] for c in cases}
    assert {"normal", "edge", "invalid"}.issubset(categories)

    for case in cases:
        if case["expected_status"] == "validation_error":
            with pytest.raises(ValidationError):
                CreditApplication.model_validate(case["input"])
        else:
            CreditApplication.model_validate(case["input"])