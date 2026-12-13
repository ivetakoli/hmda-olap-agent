"""One trace record per request. These records are the eval harness's input."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from hmda_olap_agent.pipeline.guard import GuardResult
from hmda_olap_agent.pipeline.plan import QueryPlan

Status = Literal["answered", "clarify", "refused", "blocked", "failed"]


class ValidatorTrace(BaseModel):
    ok: bool | None = None
    error: str | None = None
    repaired: bool = False


class Trace(BaseModel):
    trace_id: str = Field(default_factory=lambda: uuid4().hex)
    ts: datetime = Field(default_factory=lambda: datetime.now(UTC))
    question: str
    status: Status = "failed"
    guard: GuardResult | None = None
    retrieved_ids: list[str] = []
    reranked_ids: list[str] = []
    rerank_fallback: bool = False
    plan: QueryPlan | None = None
    path: Literal["compiled", "free_form"] | None = None
    sql: str | None = None
    validator: ValidatorTrace = Field(default_factory=ValidatorTrace)
    row_count: int | None = None
    truncated: bool = False  # the result hit the row cap and was cut
    answer: str = ""
    error: str | None = None
    models: dict[str, str] = {}
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: dict[str, float] = {}
    contract_version: str
    dataset_version: str | None = None
    prompt_version: str

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Time one pipeline stage."""
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = (time.perf_counter() - start) * 1000
            self.latency_ms[name] = round(self.latency_ms.get(name, 0.0) + elapsed, 2)

    def add_tokens(self, input_tokens: int, output_tokens: int) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens


class TraceWriter:
    """Appends traces as JSON lines, one file per day. Secrets never reach a trace."""

    def __init__(self, directory: Path, retention_days: int) -> None:
        self._directory = directory
        self._lock = threading.Lock()
        directory.mkdir(parents=True, exist_ok=True)
        cutoff = datetime.now(UTC).date() - timedelta(days=retention_days)
        for path in directory.glob("traces-*.jsonl"):
            if path.stem.removeprefix("traces-") < cutoff.isoformat():
                path.unlink()

    def write(self, trace: Trace) -> None:
        path = self._directory / f"traces-{trace.ts.date().isoformat()}.jsonl"
        with self._lock, path.open("a", encoding="utf-8") as handle:
            handle.write(trace.model_dump_json() + "\n")
