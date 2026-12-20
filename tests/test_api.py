from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.model_loader import ModelService


class StubClassifier:
    def __init__(self, pred_class: int = 1, high_risk_prob: float = 0.82):
        self.pred_class = pred_class
        self.high_risk_prob = high_risk_prob
        self.calls = 0

    def predict(self, df):
        self.calls += 1
        return [self.pred_class]

    def predict_proba(self, df):
        return [[round(1.0 - self.high_risk_prob, 4), self.high_risk_prob]]


def make_test_client(max_payload_bytes: int = 4096):
    stub = StubClassifier()
    metadata = {
        "release_version": "v1.0.0-test",
        "variant": "candidate",
        "mlflow_model_name": "credit-risk-classifier",
        "mlflow_model_version": "1",
        "mlflow_run_id": "test-run-id",
        "lineage": {
            "git_commit": "abc1234",
            "eval_version": "v1.0",
            "feature_version": "v2_full_8features_balanced",
        },
    }
    svc = ModelService(model=stub, metadata=metadata)
    settings = Settings(log_file="", max_payload_bytes=max_payload_bytes)
    app = create_app(settings=settings, model_service=svc)
    return TestClient(app), stub


VALID_PAYLOAD = {
    "checking_status": "<0",
    "duration": 24,
    "credit_history": "existing paid",
    "credit_amount": 3500,
    "savings_status": "<100",
    "employment": "1<=X<4",
    "age": 29,
    "housing": "rent",
}


def test_health_and_version():
    client, _ = make_test_client()

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "model_loaded": True,
        "model_version": "v1.0.0-test",
    }
    assert "X-Request-ID" in health.headers

    version = client.get("/version")
    assert version.status_code == 200
    body = version.json()
    assert body["release_version"] == "v1.0.0-test"
    assert body["eval_version"] == "v1.0"
    assert body["mlflow_run_id"] == "test-run-id"


def test_predict_success():
    client, stub = make_test_client()

    resp = client.post("/predict", json=VALID_PAYLOAD)
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_version"] == "v1.0.0-test"
    assert data["risk_label"] == "high_risk"
    assert data["risk_class"] == 1
    assert data["high_risk_probability"] == 0.82
    assert data["request_id"] == resp.headers["X-Request-ID"]
    assert stub.calls == 1


def test_predict_empty_body_rejected_without_model_call():
    client, stub = make_test_client()

    resp = client.post("/predict", content=b"", headers={"Content-Type": "application/json"})
    assert resp.status_code == 400
    assert "request_id" in resp.json()
    assert stub.calls == 0


def test_predict_invalid_values_and_missing_fields():
    client, stub = make_test_client()

    bad_age = {**VALID_PAYLOAD, "age": -10}
    resp_age = client.post("/predict", json=bad_age)
    assert resp_age.status_code == 422
    assert stub.calls == 0

    incomplete = {"checking_status": "<0", "duration": 12}
    resp_inc = client.post("/predict", json=incomplete)
    assert resp_inc.status_code == 422
    assert stub.calls == 0


def test_predict_security_sql_injection_and_extra_field():
    client, stub = make_test_client()

    sqli_payload = {**VALID_PAYLOAD, "checking_status": "'; DROP TABLE users; --"}
    resp_sqli = client.post("/predict", json=sqli_payload)
    assert resp_sqli.status_code == 422
    assert "Model was not invoked" in resp_sqli.json()["detail"]

    extra_field_payload = {**VALID_PAYLOAD, "admin_override": True}
    resp_extra = client.post("/predict", json=extra_field_payload)
    assert resp_extra.status_code == 422
    assert stub.calls == 0


def test_predict_payload_too_large():
    client, stub = make_test_client(max_payload_bytes=128)

    resp = client.post("/predict", json=VALID_PAYLOAD)
    assert resp.status_code == 413
    assert "request_id" in resp.json()
    assert stub.calls == 0