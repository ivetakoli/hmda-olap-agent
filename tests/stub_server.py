"""The whole API with a keyword stub instead of a model provider: no key, no cost.

    make stub        # then point the eval harness at http://localhost:8000

The stub is deliberately crude (see tests/stubs.py). It exists to exercise the real
pipeline, validator and runner end to end, and to give the harness traces to score.
Its accuracy says nothing about a real model.
"""

from __future__ import annotations

import os

from hmda_olap_agent.api.app import create_app
from hmda_olap_agent.config import Settings
from tests.stubs import KeywordLLM

settings = Settings(
    data_root=os.environ.get("DATA_ROOT", ".stub-data"),
    runner_url=os.environ.get("RUNNER_URL", "http://query-runner:8001"),
    openai_api_key="stub",  # never sent anywhere: the stub replaces the provider client
    openrouter_api_key="stub",
    chat_model="keyword-stub",
    guard_model="keyword-stub",
    rerank_model="keyword-stub",
    embedding_model="keyword-stub",
    rate_limit_per_minute=100_000,
    _env_file=None,
)  # type: ignore[arg-type]
app = create_app(settings, llm=KeywordLLM())
