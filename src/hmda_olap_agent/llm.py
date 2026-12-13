"""A thin wrapper over the model providers, so every pipeline stage can be stubbed in tests.

Chat and embedding calls use the official OpenAI SDK for both providers. Reranking has
no SDK method, so it is one small HTTP call.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import httpx
from openai import OpenAI
from pydantic import BaseModel

from hmda_olap_agent.config import Provider, Settings

OPENROUTER_URL = "https://openrouter.ai/api/v1"
ChatRole = Literal["guard", "chat"]


@dataclass(frozen=True)
class Completion[T]:
    value: T
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


class LLM(Protocol):
    def complete[T: BaseModel](
        self, role: ChatRole, system: str, user: str, schema: type[T]
    ) -> Completion[T]:
        """One structured chat call. The reply is validated against ``schema`` in code."""
        ...

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        """One relevance score per document, in the order given."""
        ...


class ProviderLLM:
    """The real client. Each provider gets its own SDK client with its own key."""

    def __init__(self, settings: Settings, timeout_s: float = 30) -> None:
        self._settings = settings
        self._clients: dict[Provider, OpenAI] = {}
        if settings.openai_api_key is not None:
            self._clients["openai"] = OpenAI(
                api_key=settings.openai_api_key.get_secret_value(), timeout=timeout_s, max_retries=1
            )
        if settings.openrouter_api_key is not None:
            self._clients["openrouter"] = OpenAI(
                api_key=settings.openrouter_api_key.get_secret_value(),
                base_url=OPENROUTER_URL,
                timeout=timeout_s,
                max_retries=1,
            )
        self._http = httpx.Client(timeout=timeout_s)

    def complete[T: BaseModel](
        self, role: ChatRole, system: str, user: str, schema: type[T]
    ) -> Completion[T]:
        provider: Provider = getattr(self._settings, f"{role}_provider")
        model: str = getattr(self._settings, f"{role}_model")
        extra: dict[str, Any] = {}
        if provider == "openrouter":
            # Ask OpenRouter to route only to providers that do not retain prompts.
            extra["extra_body"] = {"provider": {"data_collection": "deny"}}
        response = self._clients[provider].chat.completions.parse(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format=schema,
            max_completion_tokens=self._settings.max_output_tokens,
            **extra,
        )
        content = response.choices[0].message.content or ""
        usage = response.usage
        return Completion(
            # Validated here on every call: schema enforcement varies by provider behind OpenRouter.
            value=schema.model_validate_json(content),
            model=response.model,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
        )

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        client = self._clients[self._settings.embedding_provider]
        response = client.embeddings.create(model=self._settings.embedding_model, input=list(texts))
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        if self._settings.rerank_provider != "openrouter" or self._settings.openrouter_api_key is None:
            raise NotImplementedError("reranking is implemented for OpenRouter only")
        response = self._http.post(
            f"{OPENROUTER_URL}/rerank",
            headers={"Authorization": f"Bearer {self._settings.openrouter_api_key.get_secret_value()}"},
            json={"model": self._settings.rerank_model, "query": query, "documents": list(documents)},
        )
        response.raise_for_status()
        scores = [0.0] * len(documents)
        for result in response.json()["results"]:
            scores[int(result["index"])] = float(result["relevance_score"])
        return scores
