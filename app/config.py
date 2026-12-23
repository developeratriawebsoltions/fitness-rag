"""Application settings loaded from environment variables and `.env`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime configuration.

    Environment variable names are the upper-case versions of the field names
    (for example ``openai_api_key`` -> ``OPENAI_API_KEY``).
    """

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        case_sensitive=False,
    )

    # Service metadata
    app_name: str = "HiGains Fitness RAG API"
    app_version: str = "1.0.0"
    environment: str = "development"
    log_level: str = "INFO"

    # OpenAI
    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-5.4-mini"
    openai_classifier_model: str | None = None
    openai_embedding_model: str = "text-embedding-3-small"
    openai_base_url: str | None = None
    request_timeout_seconds: float = Field(default=60.0, ge=5.0, le=300.0)
    max_retries: int = Field(default=1, ge=0, le=5)
    answer_temperature: float = Field(default=0.2, ge=0.0, le=1.0)

    # Retrieval and indexing
    top_k: int = Field(default=4, ge=1, le=10)
    min_relevance: float = Field(default=0.25, ge=0.0, le=1.0)
    chunk_size: int = Field(default=900, ge=200, le=4000)
    chunk_overlap: int = Field(default=150, ge=0, le=1000)
    knowledge_base_dir: Path = PROJECT_ROOT / "knowledge_base"
    chroma_dir: Path = PROJECT_ROOT / "data" / "chroma"
    collection_name: str = "fitness_kb"

    # API protection / CORS / history
    rag_api_key: SecretStr | None = None
    cors_origins: str = ""
    max_history_messages: int = Field(default=8, ge=0, le=20)
    max_history_chars: int = Field(default=6000, ge=500, le=50000)

    @field_validator("openai_base_url", "openai_classifier_model", mode="before")
    @classmethod
    def _blank_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("collection_name")
    @classmethod
    def _valid_collection_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("COLLECTION_NAME cannot be empty.")
        return cleaned

    @model_validator(mode="after")
    def _validate_chunking(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
        return self

    @property
    def classifier_model(self) -> str:
        return self.openai_classifier_model or self.openai_model

    @property
    def openai_configured(self) -> bool:
        return bool(
            self.openai_api_key
            and self.openai_api_key.get_secret_value().strip()
        )

    @property
    def auth_enabled(self) -> bool:
        return bool(self.rag_api_key and self.rag_api_key.get_secret_value().strip())

    @property
    def openai_api_key_value(self) -> str | None:
        if not self.openai_configured:
            return None
        assert self.openai_api_key is not None
        return self.openai_api_key.get_secret_value().strip()

    @property
    def rag_api_key_value(self) -> str | None:
        if not self.auth_enabled:
            return None
        assert self.rag_api_key is not None
        return self.rag_api_key.get_secret_value().strip()

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
