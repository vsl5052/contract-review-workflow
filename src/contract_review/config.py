from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["gemini", "openai", "ollama", "mock"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: LLMProvider = "gemini"
    gemini_model: str = "gemini-2.5-flash"
    google_api_key: str = ""

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:14b"

    database_url: str = "sqlite:///./data/checkpoints.db"
    chroma_persist_dir: str = "./data/chroma"
    max_revision_loops: int = Field(default=2, ge=0, le=5)

    def validate_provider_credentials(self) -> None:
        if self.llm_provider == "gemini" and not self.google_api_key.strip():
            raise ValueError("GOOGLE_API_KEY must be set when LLM_PROVIDER=gemini")
        if self.llm_provider == "openai" and not self.openai_api_key.strip():
            raise ValueError("OPENAI_API_KEY must be set when LLM_PROVIDER=openai")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
