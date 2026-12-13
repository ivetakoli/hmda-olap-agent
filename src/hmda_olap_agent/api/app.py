"""FastAPI app: ``POST /ask``, ``GET /healthz``, ``GET /version``."""

from __future__ import annotations

import hashlib
import secrets
import threading
import time
from collections import defaultdict, deque
from functools import cache
from importlib import metadata, resources
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from hmda_olap_agent import prompts
from hmda_olap_agent.config import Settings, configure_logging
from hmda_olap_agent.llm import LLM, ProviderLLM
from hmda_olap_agent.pipeline.run import AskResponse, Pipeline
from hmda_olap_agent.runner_client import HttpRunner, Runner

MAX_BODY_BYTES = 16_384


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


@cache
def code_version() -> str:
    """Hash of this package's source, reported by /version.

    The eval harness keys its answer cache on /version, so a code change must show up
    here even when the package version is not bumped. ponytail: covers this package only,
    not runner/; the runner re-runs this package's validator, which is what changes results.
    """
    root = Path(str(resources.files("hmda_olap_agent")))
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()[:12]


class RateLimiter:
    """ponytail: in-memory sliding window per client, per process. Use the platform's limiter in a cloud."""

    def __init__(self, per_minute: int) -> None:
        self._per_minute = per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, client: str) -> bool:
        now = time.monotonic()
        with self._lock:
            hits = self._hits[client]
            while hits and now - hits[0] > 60:
                hits.popleft()
            if len(hits) >= self._per_minute:
                return False
            hits.append(now)
            return True


def create_app(
    settings: Settings | None = None, llm: LLM | None = None, runner: Runner | None = None
) -> FastAPI:
    """Build the app. Tests pass a stubbed ``llm`` and ``runner``."""
    settings = settings or Settings()  # values come from the environment
    configure_logging()
    pipeline = Pipeline.create(
        settings,
        llm or ProviderLLM(settings),
        runner or HttpRunner(settings.runner_url, settings.query_timeout_s),
    )
    limiter = RateLimiter(settings.rate_limit_per_minute)
    app = FastAPI(title="hmda-olap-agent", docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def _cap_body(request: Request, call_next: Any) -> Response:
        # ponytail: checks the declared length only. A proxy should cap chunked bodies in a cloud.
        declared = request.headers.get("content-length", "0")
        if not declared.isdigit() or int(declared) > MAX_BODY_BYTES:
            return JSONResponse({"detail": "request body too large"}, status_code=413)
        response: Response = await call_next(request)
        return response

    def _authorise(request: Request) -> None:
        token = settings.api_auth_token
        if token is not None:
            supplied = request.headers.get("authorization", "").removeprefix("Bearer ")
            if not secrets.compare_digest(supplied.encode(), token.get_secret_value().encode()):
                raise HTTPException(status_code=401, detail="missing or invalid token")
        if not limiter.allow(request.client.host if request.client else "unknown"):
            raise HTTPException(status_code=429, detail="rate limit exceeded")

    @app.post("/ask", dependencies=[Depends(_authorise)])
    def ask(body: AskRequest) -> AskResponse:
        return pipeline.ask(body.question)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/version")
    def version() -> dict[str, Any]:
        try:
            dataset_version: str | None = pipeline.runner.version().dataset_version
        except Exception:  # the runner being down must not break /version
            dataset_version = None
        return {
            "version": metadata.version("hmda-olap-agent"),
            "code_version": code_version(),
            "contract_version": pipeline.contract.version,
            "dataset_version": dataset_version,
            "prompt_version": prompts.version(),
            "models": settings.model_ids(),
            "retrieval_mode": settings.retrieval_mode,
            "sql_path": settings.sql_path,
        }

    return app
