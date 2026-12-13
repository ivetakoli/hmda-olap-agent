.PHONY: check lint types test up down stub monitoring audit

check: lint types test

lint:
	uv run ruff check .
	uv run ruff format --check .

types:
	uv run mypy

test:  ## no API key needed: the model is stubbed, the validator, runner and DuckDB are real
	uv run pytest --cov=hmda_olap_agent --cov=runner --cov-report=term-missing

up:  ## api, query-runner and ui on the demo release; needs .env with both provider keys
	docker compose up --build

down:
	docker compose down

stub:  ## the real stack with a keyword stub instead of a model: no key, no cost
	docker compose -f compose.yaml -f compose.stub.yaml up --build

monitoring:  ## needs GRAFANA_ADMIN_PASSWORD and the plugin under monitoring/plugins (see README)
	docker compose --profile monitoring up

audit:
	uv export --frozen --no-emit-project --no-emit-package hmda-contract -o requirements.audit.txt
	uv run pip-audit -r requirements.audit.txt --require-hashes
