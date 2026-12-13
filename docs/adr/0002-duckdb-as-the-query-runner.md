# 2. DuckDB as the query runner

Status: accepted. Revisit at milestone 8 with the full dataset.

## Context

The runner executes validated SQL over a gold release of Parquet files: about 14
thousand rows in the demo, on the order of 100 million at loan grain for eight years.

## Decision

Load the pinned release into a DuckDB file at startup, then reopen it with
`read_only`, `enable_external_access = false` and `lock_configuration = true`.

## Why

It runs in-process, so the runner is one small container with no server to operate.
It reads Parquet natively. Its lock-down settings are documented, and they hold when
tested with the validator bypassed.

DuckDB states that running untrusted SQL is unsafe by design and belongs in an
OS-level sandbox. So the settings are the second layer, not the last: the container
has no network, a read-only filesystem, a non-root user and no capabilities.

## Consequences

Startup copies the release, which costs time and temporary disk as data grows. The
interface is one call, `POST /query`, so a managed warehouse can replace DuckDB
behind it. Measure file size and query times on the full dataset before deciding.
