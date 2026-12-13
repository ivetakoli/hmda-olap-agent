"""Client for the query-runner service, plus the wire models both sides share."""

from __future__ import annotations

from typing import Any, Protocol

import httpx
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    sql: str = Field(min_length=1, max_length=20_000)


class QueryResult(BaseModel):
    columns: list[str]
    rows: list[list[Any]]
    truncated: bool = False


class RunnerVersion(BaseModel):
    dataset_version: str
    contract_version: str
    quality_warnings: list[str] = []  # failed checks and injected faults from the manifest


class RunnerQueryError(RuntimeError):
    """The runner refused or failed the query. The message is safe to feed back to the model."""


class Runner(Protocol):
    def version(self) -> RunnerVersion: ...

    def query(self, sql: str) -> QueryResult: ...


class HttpRunner:
    def __init__(self, base_url: str, timeout_s: float, client: httpx.Client | None = None) -> None:
        # A little longer than the runner's own query timeout, so its error arrives first.
        self._http = client or httpx.Client(base_url=base_url, timeout=timeout_s + 5)

    def version(self) -> RunnerVersion:
        response = self._http.get("/version")
        response.raise_for_status()
        return RunnerVersion.model_validate(response.json())

    def query(self, sql: str) -> QueryResult:
        try:
            response = self._http.post("/query", json={"sql": sql})
        except httpx.HTTPError as exc:
            raise RunnerQueryError(f"query runner unreachable: {type(exc).__name__}") from exc
        if response.status_code != 200:
            detail = response.json().get("detail", "query failed") if response.content else "query failed"
            raise RunnerQueryError(str(detail))
        return QueryResult.model_validate(response.json())
