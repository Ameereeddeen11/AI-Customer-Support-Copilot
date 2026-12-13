"""Centralized application settings loaded from environment variables and .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Final, Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
LLMProvider = Literal["ollama", "openai", "azure_openai"]


class Settings(BaseSettings):
    """Validated runtime configuration for API, RAG, Agent, and LLM providers."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "Customer Support Copilot API"
    app_version: str = "2.0.0"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    llm_provider: LLMProvider = "ollama"
    llm_model: str = "qwen2.5:14b"
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    llm_max_retries: int = Field(default=3, ge=0, le=10)
    max_agent_steps: int = Field(default=5, ge=1, le=20)

    ollama_host: str = "http://localhost:11434"

    openai_api_key: SecretStr | None = None
    openai_base_url: str | None = None

    azure_openai_api_key: SecretStr | None = None
    azure_openai_endpoint: str | None = None
    azure_openai_deployment: str | None = None
    azure_openai_api_version: str = "2024-10-21"

    embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2"
    embedding_local_files_only: bool = False

    chroma_path: Path = PROJECT_ROOT / "chroma_db"
    chroma_collection_name: str = "e-shop-catalog"
    orders_db_path: Path = PROJECT_ROOT / "data" / "orders.db"

    similarity_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    rag_top_k: int = Field(default=3, ge=1, le=20)
    chunk_max_chars: int = Field(default=450, ge=100, le=4000)
    chunk_overlap_chars: int = Field(default=60, ge=0, le=1000)

    @model_validator(mode="after")
    def validate_chunking(self) -> Settings:
        if self.chunk_overlap_chars >= self.chunk_max_chars:
            raise ValueError("chunk_overlap_chars must be strictly less than chunk_max_chars")
        return self


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
