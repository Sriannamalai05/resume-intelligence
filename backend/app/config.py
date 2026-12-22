from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    app_name: str = "Resume Intelligence API"
    frontend_origin: str = "http://localhost:5173"
    database_url: str = "postgresql+psycopg://hiremolize:hiremolize@localhost:5432/hiremolize"
    qdrant_path: str = "storage/qdrant"
    qdrant_url: str | None = None
    redis_url: str = "redis://localhost:6379/0"
    celery_enabled: bool = False
    gemini_api_key: str | None = None
    gemini_chat_model: str = "gemini-3.6-flash"
    gemini_chat_fallback_model: str = "gemini-3.5-flash-lite"
    gemini_bulk_model: str = Field(
        default="gemini-3.8-flash", validation_alias=AliasChoices("GEMINI_BULK_MODEL", "GEMINI_MODEL")
    )
    gemini_review_model: str = "gemini-3.8-flash"
    gemini_embedding_model: str = "gemini-embedding-001"
    extraction_max_chars_per_call: int = 14000
    upload_dir: str = "storage/resumes"
    max_upload_bytes: int = 15 * 1024 * 1024
    upload_chunk_limit: int = 50
    admin_reconciliation_token: str | None = None

    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", extra="ignore")

    @property
    def resolved_qdrant_path(self) -> Path:
        path = Path(self.qdrant_path)
        return path if path.is_absolute() else PROJECT_ROOT / path

    @property
    def resolved_upload_dir(self) -> Path:
        path = Path(self.upload_dir)
        return path if path.is_absolute() else BACKEND_ROOT / path


@lru_cache
def get_settings() -> Settings:
    return Settings()
