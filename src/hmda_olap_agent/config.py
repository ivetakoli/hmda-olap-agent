"""Typed settings for the API service. All configuration comes from the environment."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Literal, Self
from urllib.parse import urlparse
from urllib.request import url2pathname

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["openai", "openrouter"]
ROLES = ("guard", "rerank", "chat", "embedding")


def local_path(uri: str) -> Path:
    """``DATA_ROOT`` as a local path. ponytail: file:// and plain paths only, as in the lakehouse."""
    parsed = urlparse(uri)
    if parsed.scheme == "file":
        return Path(url2pathname(parsed.path))
    if parsed.scheme == "" or len(parsed.scheme) == 1:
        return Path(uri)
    raise ValueError(f"DATA_ROOT scheme not supported yet: {parsed.scheme}://")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    env: Literal["local", "cloud"] = "local"
    data_root: str = "file:///data"
    runner_url: str = "http://query-runner:8001"
    api_auth_token: SecretStr | None = None

    openai_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None
    guard_provider: Provider = "openrouter"
    guard_model: str = "openai/gpt-oss-safeguard-20b"
    rerank_provider: Provider = "openrouter"
    rerank_model: str = "qwen/qwen3-reranker-8b"
    chat_provider: Provider = "openai"
    chat_model: str = "gpt-6.2-sol"
    embedding_provider: Provider = "openai"
    embedding_model: str  # no default on purpose: an open decision in the spec

    # Experiment switches, stated in advance in the eval repo.
    retrieval_mode: Literal["none", "retrieval", "rerank"] = "rerank"
    sql_path: Literal["auto", "free_form"] = "auto"

    query_timeout_s: float = Field(default=10, gt=0)
    max_rows: int = Field(default=1000, gt=0)
    max_output_tokens: int = Field(default=1024, gt=0)
    rate_limit_per_minute: int = Field(default=30, gt=0)
    trace_retention_days: int = Field(default=30, gt=0)

    @field_validator("api_auth_token", "openai_api_key", "openrouter_api_key", mode="before")
    @classmethod
    def _blank_is_unset(cls, value: object) -> object:
        # `API_AUTH_TOKEN=` in .env arrives as "", which would pass the checks below as set.
        return None if isinstance(value, str) and not value.strip() else value

    @model_validator(mode="after")
    def _keys_and_auth(self) -> Self:
        # Without this, the OpenAI SDK falls back to OPENAI_API_KEY and would send it to OpenRouter.
        for role in ROLES:
            provider = getattr(self, f"{role}_provider")
            if getattr(self, f"{provider}_api_key") is None:
                raise ValueError(f"{role} uses {provider}, but {provider.upper()}_API_KEY is not set")
        if self.env != "local" and self.api_auth_token is None:
            raise ValueError("API_AUTH_TOKEN is required outside local mode")
        return self

    @property
    def state_dir(self) -> Path:
        return local_path(self.data_root)

    def model_ids(self) -> dict[str, str]:
        return {role: getattr(self, f"{role}_model") for role in ROLES}


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "trace_id": getattr(record, "trace_id", None),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def configure_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_JsonFormatter())
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
    logging.getLogger("httpx").setLevel(logging.WARNING)  # request lines only add noise
