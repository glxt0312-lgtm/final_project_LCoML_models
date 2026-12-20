FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_ENV=docker \
    MODEL_PATH=/app/artifacts/published/active/model.joblib \
    MODEL_METADATA_PATH=/app/artifacts/published/active/metadata.json \
    LOG_FILE=""

RUN pip install --no-cache-dir \
    fastapi \
    "uvicorn[standard]" \
    pydantic \
    pydantic-settings \
    python-dotenv \
    scikit-learn \
    pandas \
    numpy \
    joblib

COPY app/ /app/app/
COPY artifacts/published/ /app/artifacts/published/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]