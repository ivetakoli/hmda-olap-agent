"""query-runner: the only service that holds the data. No network, no API key.

At startup it loads the pinned gold release into a local DuckDB file, then reopens that
file read-only with external access disabled and the configuration locked. It accepts
one call, ``POST /query``, and re-runs the validator before executing.

DuckDB itself says running untrusted SQL is unsafe by design and belongs in an
OS-level sandbox. The locked-down container in compose.yaml is that sandbox.
"""

from __future__ import annotations

import logging
import tempfile
import threading
from collections.abc import Iterable
from pathlib import Path

import duckdb
from fastapi import FastAPI, HTTPException
from hmda_contract import Manifest, load_contract
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from hmda_olap_agent.config import configure_logging, local_path
from hmda_olap_agent.pipeline.validate import Policy, SqlRejectedError, validate
from hmda_olap_agent.runner_client import QueryRequest, QueryResult, RunnerVersion

logger = logging.getLogger(__name__)


class RunnerSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    data_root: str = "file:///data"
    dataset_version: str
    query_timeout_s: float = Field(default=10, gt=0)
    max_rows: int = Field(default=1000, gt=0)
    memory_limit: str = "1GB"
    threads: int = Field(default=2, gt=0)
    database_path: Path = Path(tempfile.gettempdir()) / "hmda.duckdb"

    @property
    def release_dir(self) -> Path:
        return local_path(self.data_root) / "releases" / self.dataset_version


def build_database(release_dir: Path, target: Path, tables: Iterable[str]) -> None:
    """Copy the gold Parquet tables into a fresh DuckDB file."""
    target.unlink(missing_ok=True)
    with duckdb.connect(str(target)) as con:
        for table in tables:  # names come from the contract, never from a request
            files = (release_dir / table / "*.parquet").as_posix()
            con.execute(f'CREATE TABLE "{table}" AS SELECT * FROM read_parquet(?)', [files])  # noqa: S608


def open_locked(target: Path, settings: RunnerSettings) -> duckdb.DuckDBPyConnection:
    """Reopen the database so that even a validator bypass cannot read files or write."""
    con = duckdb.connect(
        str(target),
        read_only=True,
        config={
            "enable_external_access": False,
            "autoinstall_known_extensions": False,
            "autoload_known_extensions": False,
            "memory_limit": settings.memory_limit,
            "threads": settings.threads,
        },
    )
    con.execute("SET lock_configuration = true")
    return con


def create_app(settings: RunnerSettings | None = None) -> FastAPI:
    settings = settings or RunnerSettings()  # values come from the environment
    configure_logging()
    contract = load_contract()
    manifest = Manifest.model_validate_json((settings.release_dir / "manifest.json").read_text("utf-8"))
    if manifest.contract_version != contract.version:
        raise RuntimeError(
            f"release {manifest.dataset_version} was built with contract {manifest.contract_version}, "
            f"this service pins {contract.version}"
        )
    build_database(settings.release_dir, settings.database_path, contract.table_names())
    database = open_locked(settings.database_path, settings)
    policy = Policy.from_contract(contract, settings.max_rows)
    version = RunnerVersion(
        dataset_version=manifest.dataset_version,
        contract_version=manifest.contract_version,
        quality_warnings=[f"{c.name}: {c.detail}" for c in manifest.checks if not c.passed],
    )
    logger.info("serving release %s read-only", manifest.dataset_version)
    app = FastAPI(title="hmda-query-runner", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.database = database  # for the lock-down tests, which bypass the validator

    @app.post("/query")
    def query(body: QueryRequest) -> QueryResult:
        try:
            validated = validate(body.sql, policy)
        except SqlRejectedError as exc:
            raise HTTPException(status_code=400, detail=f"rejected: {exc}") from exc
        cursor = database.cursor()
        timer = threading.Timer(settings.query_timeout_s, cursor.interrupt)
        timer.start()
        try:
            cursor.execute(validated.sql)
            rows = cursor.fetchmany(settings.max_rows + 1)
            columns = [column[0] for column in cursor.description or []]
        except duckdb.InterruptException as exc:
            raise HTTPException(status_code=408, detail="query timed out") from exc
        except duckdb.Error as exc:
            raise HTTPException(status_code=400, detail=f"query failed: {str(exc).splitlines()[0]}") from exc
        finally:
            timer.cancel()
            cursor.close()
        truncated = len(rows) > settings.max_rows
        return QueryResult(
            columns=columns, rows=[list(row) for row in rows[: settings.max_rows]], truncated=truncated
        )

    @app.get("/version")
    def get_version() -> RunnerVersion:
        return version

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    return app
