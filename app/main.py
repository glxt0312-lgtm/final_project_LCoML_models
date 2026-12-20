import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.config import Settings, get_settings
from app.model_loader import ModelService
from app.schemas import CreditApplication, PredictionResponse

logger = logging.getLogger("credit_risk_api")
logging.basicConfig(level=logging.INFO, format="%(message)s")


def write_structured_log(record: dict[str, Any], log_file: str) -> None:
    line = json.dumps(record, ensure_ascii=False)
    logger.info(line)
    if log_file:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def create_app(
    settings: Settings | None = None,
    model_service: ModelService | None = None,
) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if getattr(application.state, "model_service", None) is None:
            application.state.model_service = model_service or ModelService.from_files(
                cfg.model_path, cfg.model_metadata_path
            )
        yield

    app = FastAPI(
        title="Credit Risk Scoring API",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    if model_service is not None:
        app.state.model_service = model_service

    @app.middleware("http")
    async def request_guard_and_logging(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        request.state.request_id = request_id
        start = time.perf_counter()

        body = await request.body()
        payload_bytes = len(body)

        svc: ModelService | None = getattr(app.state, "model_service", None)
        model_version = svc.version if svc else "unloaded"

        if payload_bytes > cfg.max_payload_bytes:
            latency_ms = round((time.perf_counter() - start) * 1000, 3)
            write_structured_log(
                {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    "model_version": model_version,
                    "payload_bytes": payload_bytes,
                    "latency_ms": latency_ms,
                    "error": "payload_too_large",
                },
                cfg.log_file,
            )
            return JSONResponse(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                content={
                    "request_id": request_id,
                    "detail": f"Payload exceeds limit of {cfg.max_payload_bytes} bytes",
                },
                headers={"X-Request-ID": request_id},
            )

        if request.method == "POST" and request.url.path == "/predict" and payload_bytes == 0:
            latency_ms = round((time.perf_counter() - start) * 1000, 3)
            write_structured_log(
                {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": status.HTTP_400_BAD_REQUEST,
                    "model_version": model_version,
                    "payload_bytes": 0,
                    "latency_ms": latency_ms,
                    "error": "empty_request_body",
                },
                cfg.log_file,
            )
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={
                    "request_id": request_id,
                    "detail": "Empty request body. Provide a valid JSON credit application.",
                },
                headers={"X-Request-ID": request_id},
            )

        response = await call_next(request)
        latency_ms = round((time.perf_counter() - start) * 1000, 3)
        response.headers["X-Request-ID"] = request_id

        log_entry = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "model_version": model_version,
            "payload_bytes": payload_bytes,
            "latency_ms": latency_ms,
        }
        pred_summary = getattr(request.state, "prediction_summary", None)
        if pred_summary:
            log_entry.update(pred_summary)
        write_structured_log(log_entry, cfg.log_file)
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        request_id = getattr(request.state, "request_id", "unknown")
        safe_errors = [
            {
                "field": ".".join(str(loc) for loc in err.get("loc", [])),
                "message": err.get("msg", "Invalid value"),
            }
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "request_id": request_id,
                "detail": "Validation failed. Model was not invoked.",
                "errors": safe_errors,
            },
            headers={"X-Request-ID": request_id},
        )

    @app.get("/health")
    def health():
        svc: ModelService | None = getattr(app.state, "model_service", None)
        return {
            "status": "ok" if svc is not None else "degraded",
            "model_loaded": svc is not None,
            "model_version": svc.version if svc else None,
        }

    @app.get("/version")
    def version():
        svc: ModelService = app.state.model_service
        lineage = svc.metadata.get("lineage", {})
        return {
            "release_version": svc.version,
            "variant": svc.metadata.get("variant"),
            "mlflow_model_name": svc.metadata.get("mlflow_model_name"),
            "mlflow_model_version": svc.metadata.get("mlflow_model_version"),
            "mlflow_run_id": svc.metadata.get("mlflow_run_id"),
            "git_commit": lineage.get("git_commit"),
            "eval_version": lineage.get("eval_version"),
            "feature_version": lineage.get("feature_version"),
        }

    @app.post("/predict", response_model=PredictionResponse)
    def predict(application: CreditApplication, request: Request):
        svc: ModelService = app.state.model_service
        t0 = time.perf_counter()
        pred_class, high_risk_prob = svc.predict(application)
        latency_ms = round((time.perf_counter() - t0) * 1000, 3)

        risk_label = "high_risk" if pred_class == 1 else "low_risk"
        request.state.prediction_summary = {
            "risk_label": risk_label,
            "high_risk_probability": high_risk_prob,
            "inference_ms": latency_ms,
        }

        return PredictionResponse(
            request_id=request.state.request_id,
            model_version=svc.version,
            risk_label=risk_label,
            risk_class=pred_class,
            high_risk_probability=high_risk_prob,
            latency_ms=latency_ms,
        )

    return app


app = create_app()