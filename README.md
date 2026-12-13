# hmda-olap-agent

A chatbot that answers questions about public HMDA mortgage data. Models propose;
deterministic code decides what runs. The model never holds more database power than
one read-only, allowlisted `SELECT`.

One of three repos:

| Repo | Role |
| --- | --- |
| [hmda-spark-lakehouse](https://github.com/ivetakoli/hmda-spark-lakehouse) | Builds the gold release and owns the `hmda-contract` package |
| **hmda-olap-agent** (this one) | Chatbot API, query runner, thin UI |
| [hmda-agent-evals](https://github.com/ivetakoli/hmda-agent-evals) | Measures whether the answers are right |

## Tech stack

**GenAI:** **LLM** · **safety guard model** · **reranker** · **embeddings** · **retrieval (RAG) over the data contract**

**Platform:** **OpenAI API** · **OpenRouter** · **FastAPI** · **DuckDB** · **SQLGlot** · **Streamlit** · **Pydantic** · **Docker** · **Grafana**

Four kinds of model each do one job: a guard model screens the question, embeddings
and a reranker pick the relevant contract items, and an LLM plans the query and words
the answer as structured output. Code does the rest: a FastAPI service orchestrates
the steps, SQLGlot validates every statement on its syntax tree, and DuckDB runs it
read-only over the Parquet release. Streamlit is the UI, Grafana the optional
dashboard, and Docker Compose keeps the data and the model keys in separate containers.

Model IDs are defaults set by environment variables.

## Quickstart (60 seconds)

Needs Docker and a demo release in the `hmda-data` volume (one command in
[hmda-spark-lakehouse](../hmda-spark-lakehouse)).

```bash
cp .env.example .env      # add OPENAI_API_KEY, OPENROUTER_API_KEY, EMBEDDING_MODEL
docker compose up --build
# UI  http://localhost:8501      API  http://localhost:8000
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "What was the denial rate by year?"}'
```

Without keys, `make stub` runs the same stack with a keyword stub in place of the
model. It exercises the real pipeline, validator and runner at no cost. The stub is
crude on purpose; its answers say nothing about a real model.

## How a question is answered

```text
question -> guard -> retrieve -> rerank -> plan -> compile or draft SQL -> validate -> execute -> answer
              |                                                               |
              +-- blocked: straight to the reply        rejected: one repair attempt, then a failure message
```

| Step | Who decides | What it does |
| --- | --- | --- |
| Guard | Safety model | Applies `prompts/guard_policy.md`. Fails closed. |
| Retrieve | Code | Top 20 contract items by cosine similarity, brute force in NumPy. |
| Rerank | Reranker model | Scores candidates; best 6 kept. Fails open to retrieval order. |
| Plan | Chat model | Returns `intent`, `metric_ids`, `dimensions`, `filters`, `assumptions`. No SQL. |
| Compile | Code | Builds SQL from the contract's metric definitions when the plan is covered. |
| Draft SQL | Chat model | Only when the question falls outside the contract's metrics. |
| Validate | Code (SQLGlot) | One `SELECT`; allowlisted node types, tables, columns, functions; row limit, with a caveat when it cuts a result; small-group suppression. |
| Execute | Query runner | Re-validates, then runs in a locked-down, read-only DuckDB. |
| Answer | Chat model + code | The model words the rows. Code appends SQL, definitions, dataset version and caveats. |

Every request writes one trace: guard verdict, retrieved and reranked IDs, plan, path
taken, SQL, validator result, row count, answer, model IDs, tokens, latency per stage,
contract, dataset and prompt versions. `POST /ask` returns the trace too, and the eval
harness scores it.

## Security

The design assumes the model will eventually be tricked and makes sure that does not
matter: the service that talks to model providers holds no data, and the service that
holds data has no network and no key.

| Service | Model keys | Outbound network | Data |
| --- | --- | --- | --- |
| `api` | Yes | Yes | No |
| `query-runner` | No | No | Yes, read-only |
| `ui` | No | See limitations | No |

| Threat | Control | Verified by |
| --- | --- | --- |
| Prompt injection in the question | Guard model, fixed rules, structured output only, no tools | Guard suite (eval repo) |
| SQL that writes or reads files | SQLGlot allowlist | `tests/test_validate.py` |
| A validator bypass | DuckDB opened read-only, external access off, configuration locked | `tests/test_runner.py::TestLockDown` |
| A DuckDB escape | Runner container: internal network, read-only filesystem, non-root, all capabilities dropped, memory, CPU and PID limits | Compose assertions in CI |
| Resource exhaustion | 1,000-row limit, 10-second timeout, memory limit, body cap, rate limit | `tests/test_api.py`, `tests/test_runner.py` |
| Injection through data values | Rows reach the answer model inside a `<data>` delimiter; that model cannot trigger SQL; the UI renders plain text | `tests/test_api.py`, poisoned fault release |
| Secret leakage | One key per provider, `api` only; never in images, logs, traces or the repo; gitleaks | CI |
| Sensitive inference about small groups | Any `SELECT` touching a sensitive column must return `COUNT(*)`; groups under 30 are suppressed | `tests/test_validate.py`, `tests/test_compile.py` |
| Overclaiming on fair lending | Caveat appended by code; compliance verdicts refused by policy | Overclaiming suite (eval repo) |
| Cost abuse | Auth token outside local mode, rate limit, token cap per request | `tests/test_api.py` |
| Supply chain | Lockfile with hashes, `pip-audit`, Dependabot, base images pinned by digest, Trivy | CI |

**Data handling.** Questions go to OpenRouter (guard, reranker) and OpenAI (chat).
Result rows go to OpenAI only. OpenRouter chat requests ask it to deny data collection.
HMDA is public data, so nothing confidential leaves. Traces stay on a local volume
with a retention setting.

## Configuration

Every role has a provider setting and a model setting, so a role moves between OpenAI
and OpenRouter without a code change. The settings class refuses to start when a
role's provider has no key: otherwise the OpenAI SDK falls back to `OPENAI_API_KEY`
and would send it to OpenRouter.

`ENV`, `DATA_ROOT`, `DATASET_VERSION`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`,
`GUARD_PROVIDER`, `GUARD_MODEL`, `RERANK_PROVIDER`, `RERANK_MODEL`, `CHAT_PROVIDER`,
`CHAT_MODEL`, `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`, `RUNNER_URL`, `API_AUTH_TOKEN`,
`QUERY_TIMEOUT_S`, `MAX_ROWS`, plus two experiment switches: `RETRIEVAL_MODE`
(`none`, `retrieval`, `rerank`) and `SQL_PATH` (`auto`, `free_form`).

### Which dataset version is served

The release is pinned by one setting, `DATASET_VERSION`, and only the query runner
reads it. Nothing picks "the latest" on its own.

| Where | What it does |
| --- | --- |
| `.env`, line `DATASET_VERSION=...` | The value you normally change |
| `compose.yaml`, `query-runner` environment | Passes it to the runner; falls back to `2026.11.1` when unset |
| A variable set in your shell | Overrides `.env` for that one command |

At startup the runner loads `releases/<DATASET_VERSION>` from the `hmda-data` volume
and refuses to start if the folder is missing or was built with another contract
version. The API has no version setting: it asks the runner on every request, so the
version in a response, a trace or the UI is always the one actually served.

To list the releases you can serve:

```bash
docker compose run --rm --no-deps query-runner ls /data/releases
```

To switch, change the line in `.env` and recreate the runner only. The API and the UI
keep running and report the new version on the next request:

```bash
docker compose up -d --wait query-runner
```

For a one-off switch without editing `.env`, for example to a fault release:

```bash
DATASET_VERSION=2026.11.1-fault-duplicate_file docker compose up -d --wait query-runner
```

In PowerShell: `$env:DATASET_VERSION = "..."; docker compose up -d --wait query-runner`.

**Why a setting and a restart, not a switch at runtime.** A release is immutable and
the runner opens it read-only with its configuration locked. Changing data under a
running service would need the very write access the lock-down removes. A pinned
version also keeps results reproducible: an eval run or a trace names one release, and
a newly built release can never change answers until someone chooses it.

## Monitoring (optional)

```bash
GRAFANA_ADMIN_PASSWORD=... docker compose --profile monitoring up
```

One Grafana dashboard reads the files the three repos already write: release
manifests, traces and eval summaries. It uses the MotherDuck DuckDB data source,
which is **unsigned**: download a release from
[grafana-duckdb-datasource](https://github.com/motherduckdb/grafana-duckdb-datasource/releases),
check its checksum, and unzip it to `monitoring/plugins/motherduck-duckdb-datasource`.
Grafana is told to allow that one plugin by ID. Keep it to the local profile.

## Decisions and trade-offs

- **DuckDB as the runner** (`docs/adr/0002`): in-process, reads Parquet, and has
  documented lock-down settings.
- **Guard and reranker models** (`docs/adr/0003`): dedicated small models, each
  behind an interface, each measured in the evals instead of trusted.
- **A split runner** (`docs/adr/0004`): keys and data never share a process.
- **Compiled SQL first.** When the plan is covered by the contract, code writes the
  query. Free-form SQL is the fallback, and the trace records which path ran.
- **One image, three commands.** The services differ in what compose gives them, not
  in what is installed.
- **The API listens on 18000 inside the Docker network and is published as 8000 on
  the host.** The two differ on purpose. Rancher Desktop adds a catch-all NAT rule for
  every port published on `127.0.0.1`, and that rule also swallows
  container-to-container traffic to the same port number. Other containers call
  `http://api:18000`; from your machine it is still `http://localhost:8000`.

## Development

```bash
make check     # ruff, mypy, pytest. No API key needed.
```

Data: FFIEC and CFPB, public domain. Code: MIT.
