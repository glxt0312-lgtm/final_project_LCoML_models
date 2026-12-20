from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "local"
    model_path: Path = Path("artifacts/published/active/model.joblib")
    model_metadata_path: Path = Path("artifacts/published/active/metadata.json")
    log_level: str = "INFO"
    log_file: str = "logs/service_requests.jsonl"
    max_payload_bytes: int = 4096


def get_settings() -> Settings:
    return Settings()