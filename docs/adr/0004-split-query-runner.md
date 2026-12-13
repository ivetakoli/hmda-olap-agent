# 4. The query runner is a separate service

Status: accepted

## Context

One process could call the model and run the SQL. Then a single compromise would
hold both the provider keys and the data, with a network route out.

## Decision

Two services. `api` talks to the model providers and holds no data. `query-runner`
holds the data, mounted read-only, and has no key and no outbound network. They share
one internal network and one call, `POST /query`. The runner re-runs the validator.

## Why

The design assumes the model will eventually be tricked. With the split, a tricked
model can at most get a validated `SELECT` executed. A validator bug reaches a
read-only database with external access disabled. A DuckDB escape lands in a
container with nothing to steal and nowhere to send it.

## Consequences

One more container and one network hop per query. Both services ship in one image;
what separates them is the keys, network and mounts compose gives each.
