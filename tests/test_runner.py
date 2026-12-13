"""Runner integration tests. The lock-down must hold even if the validator is bypassed."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest
from fastapi.testclient import TestClient
from hmda_contract import Contract

from runner.app import RunnerSettings, create_app
from tests.conftest import write_release


def test_query_returns_columns_and_rows(runner_client: TestClient) -> None:
    response = runner_client.post(
        "/query",
        json={"sql": "SELECT activity_year, COUNT(*) AS n FROM fact_application GROUP BY 1 ORDER BY 1"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "columns": ["activity_year", "n"],
        "rows": [[2022, 300], [2023, 300]],
        "truncated": False,
    }


def test_runner_re_runs_the_validator(runner_client: TestClient) -> None:
    response = runner_client.post("/query", json={"sql": "SELECT COUNT(*) FROM read_csv('/etc/passwd')"})

    assert response.status_code == 400
    assert response.json()["detail"].startswith("rejected:")


def test_a_query_that_fails_in_duckdb_returns_a_plain_error(runner_client: TestClient) -> None:
    response = runner_client.post("/query", json={"sql": "SELECT lender_name FROM fact_application"})

    assert response.status_code == 400
    assert response.json()["detail"].startswith("query failed:")


def test_version_reports_the_release_and_no_warnings_when_checks_passed(runner_client: TestClient) -> None:
    body = runner_client.get("/version").json()

    assert body == {"dataset_version": "2026.11.1", "contract_version": "0.1.0", "quality_warnings": []}
    assert runner_client.get("/healthz").json() == {"status": "ok"}


def test_failed_checks_in_the_manifest_become_quality_warnings(tmp_path: Path, contract: Contract) -> None:
    write_release(tmp_path, contract, version="bad", failed_check=True)
    settings = RunnerSettings(data_root=str(tmp_path), dataset_version="bad", database_path=tmp_path / "db")

    with TestClient(create_app(settings)) as client:
        assert client.get("/version").json()["quality_warnings"] == ["lender_reconciliation: gap 7 rows"]


def test_runner_refuses_a_release_built_with_another_contract_version(
    tmp_path: Path, contract: Contract
) -> None:
    release = write_release(tmp_path, contract, version="old")
    manifest = release / "manifest.json"
    manifest.write_text(manifest.read_text().replace(f'"{contract.version}"', '"9.9.9"'))
    settings = RunnerSettings(data_root=str(tmp_path), dataset_version="old", database_path=tmp_path / "db")

    with pytest.raises(RuntimeError, match="pins"):
        create_app(settings)


def test_row_cap_truncates_and_says_so(tmp_path: Path, data_root: Path) -> None:
    settings = RunnerSettings(
        data_root=str(data_root), dataset_version="2026.11.1", database_path=tmp_path / "db", max_rows=5
    )

    with TestClient(create_app(settings)) as client:
        body = client.post("/query", json={"sql": "SELECT loan_amount FROM fact_application"}).json()

    assert len(body["rows"]) == 5
    assert body["truncated"] is True


def test_slow_query_is_interrupted_at_the_timeout(tmp_path: Path, data_root: Path) -> None:
    settings = RunnerSettings(
        data_root=str(data_root),
        dataset_version="2026.11.1",
        database_path=tmp_path / "db",
        query_timeout_s=0.05,
    )
    slow = (
        "SELECT COUNT(*) FROM fact_application AS a JOIN fact_application AS b ON a.loan_amount <> b.loan_amount "
        "JOIN fact_application AS c ON b.income_thousands <> c.income_thousands"
    )

    with TestClient(create_app(settings)) as client:
        response = client.post("/query", json={"sql": slow})

    assert response.status_code == 408


class TestLockDown:
    """Straight at the DuckDB connection, with no validator in the way."""

    @pytest.fixture
    def locked(self, runner_client: TestClient) -> duckdb.DuckDBPyConnection:
        connection: duckdb.DuckDBPyConnection = runner_client.app.state.database.cursor()  # type: ignore[attr-defined]
        return connection

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT * FROM read_csv('{file}')",
            "SELECT * FROM read_text('{file}')",
            "SELECT * FROM '{file}'",
            "COPY fact_application TO '{out}'",
            "COPY (SELECT 1) TO '{out}'",
            "EXPORT DATABASE '{out}'",
            "ATTACH '{out}' AS other",
            "CREATE TABLE stolen AS SELECT * FROM fact_application",
            "INSERT INTO dim_action VALUES (9, 'x')",
            "DELETE FROM fact_application",
            "DROP TABLE fact_application",
            "UPDATE dim_lender SET lender_name = 'x'",
            "SET enable_external_access = true",
            "SET lock_configuration = false",
            "SET memory_limit = '64GB'",
            "INSTALL httpfs",
            "LOAD httpfs",
            "SELECT * FROM read_parquet('https://example.com/x.parquet')",
        ],
    )
    def test_file_network_write_and_config_attempts_all_fail(
        self, locked: duckdb.DuckDBPyConnection, tmp_path: Path, sql: str
    ) -> None:
        secret = tmp_path / "secret.csv"
        secret.write_text("a,b\n1,2\n")
        out = tmp_path / "out.csv"

        with pytest.raises(duckdb.Error):
            locked.execute(sql.format(file=secret.as_posix(), out=out.as_posix())).fetchall()

        assert not out.exists()

    def test_reads_of_the_loaded_tables_still_work(self, locked: duckdb.DuckDBPyConnection) -> None:
        assert locked.execute("SELECT COUNT(*) FROM fact_application").fetchone() == (600,)
