"""Compiled path: build SQL from the contract's metric definitions. The model writes none.

Every identifier comes from the contract. The only model-supplied text that reaches
the SQL is filter values, and those are emitted as escaped literals.
"""

from __future__ import annotations

from hmda_contract import Contract, Dimension, Metric
from sqlglot import exp

from hmda_olap_agent.pipeline.plan import Filter, QueryPlan

RECORD_COUNT = "record_count"


class NotCompilableError(ValueError):
    """The plan falls outside the contract's metrics, so the free-form path must handle it."""


def _literal(value: str, logical_type: str) -> str:
    if logical_type in {"integer", "number"}:
        try:
            number = int(value) if logical_type == "integer" else float(value)
        except ValueError as exc:
            raise NotCompilableError(f"not a number: {value!r}") from exc
        return exp.Literal.number(number).sql(dialect="duckdb")
    return exp.Literal.string(value).sql(dialect="duckdb")


def _coded_value(value: str, dim: Dimension, contract: Contract) -> str:
    """Map a filter value to what a coded column actually holds, e.g. "FHA" to "FHA insured".

    The model supplies filter values. A label that is slightly off would run and silently
    return nothing, so only an exact or unambiguous match compiles.
    """
    codes = contract.code_lists.columns.get(dim.column.removesuffix("_name"))
    if not codes:
        return value  # free text, such as a lender name
    stored = list(codes.values() if dim.column.endswith("_name") else codes)
    if value in stored:
        return value
    wanted = value.casefold()
    for matches in (str.__eq__, str.startswith, str.__contains__):
        hits = [label for label in stored if matches(label.casefold(), wanted)]
        if len(hits) == 1:
            return hits[0]
    raise NotCompilableError(f"{value!r} is not a value of {dim.name}")


def _predicate(item: Filter, dim: Dimension, contract: Contract) -> str:
    logical_type = contract.logical_type(dim.table, dim.column)
    values = [_literal(_coded_value(value, dim, contract), logical_type) for value in item.values]
    if item.op == "in" or len(values) > 1:
        negate = "NOT " if item.op == "!=" else ""
        return f"{dim.column} {negate}IN ({', '.join(values)})"
    return f"{dim.column} {'<>' if item.op == '!=' else '='} {values[0]}"


def _resolve(plan: QueryPlan, contract: Contract) -> tuple[list[Metric], list[Dimension], list[Dimension]]:
    semantic = contract.semantic
    if plan.needs_calculation:
        # A metric returns values. Arithmetic across them belongs in SQL, never in the answer step.
        raise NotCompilableError("the question asks for a calculation across metric values")
    if not plan.metric_ids:
        raise NotCompilableError("the plan names no metric")
    try:
        metrics = [semantic.metric(metric_id) for metric_id in plan.metric_ids]
        dims = [semantic.dimension(name) for name in dict.fromkeys(plan.dimensions)]
        filter_dims = [semantic.dimension(item.dimension) for item in plan.filters]
    except KeyError as exc:
        raise NotCompilableError(str(exc.args[0])) from exc
    for metric in metrics:
        for dim in dims:
            if dim.name not in metric.dimensions:
                raise NotCompilableError(f"{metric.id} cannot be grouped by {dim.name}")
        for dim in filter_dims:
            if dim.name not in metric.filters:
                raise NotCompilableError(f"{metric.id} cannot be filtered by {dim.name}")
        if metric.share_over is not None and metric.share_over not in plan.dimensions:
            raise NotCompilableError(f"{metric.id} must be grouped by {metric.share_over}")
    if len({metric.table for metric in metrics}) != 1:
        raise NotCompilableError("metrics come from different tables")
    if plan.order_by_metric is not None and plan.order_by_metric not in plan.metric_ids:
        raise NotCompilableError("order_by_metric is not one of the requested metrics")
    return metrics, dims, filter_dims


def _metric_sql(metric: Metric, group_columns: list[str]) -> str:
    if metric.share_over is None:
        return metric.sql
    # ponytail: the share's denominator is computed after small-group suppression, so
    # suppressed groups drop out of it. Fine while shares are over non-sensitive dimensions.
    others = [column for column in group_columns if column != metric.share_over]
    window = f"PARTITION BY {', '.join(others)}" if others else ""
    return f"{metric.sql} * 1.0 / NULLIF(SUM({metric.sql}) OVER ({window}), 0)"


def compile_plan(plan: QueryPlan, contract: Contract, max_rows: int = 1000) -> str:
    """Turn a plan into SQL, or raise ``NotCompilableError``."""
    metrics, dims, filter_dims = _resolve(plan, contract)
    table = metrics[0].table
    group_columns = [dim.column for dim in dims]

    joins: dict[str, str] = {}
    for dim in [*dims, *filter_dims]:
        if dim.table != table and dim.join_key is not None:
            joins[dim.table] = f"JOIN {dim.table} USING ({dim.join_key})"

    select = [*group_columns, *[f"{_metric_sql(m, group_columns)} AS {m.id}" for m in metrics]]
    sensitive = contract.sensitive_columns()
    if any(dim.column in sensitive for dim in [*dims, *filter_dims]):
        select.append(f"COUNT(*) AS {RECORD_COUNT}")

    sql = f"SELECT {', '.join(select)} FROM {table}"  # noqa: S608 - contract identifiers, escaped literals
    if joins:
        sql += " " + " ".join(joins.values())
    if plan.filters:
        predicates = [
            _predicate(item, dim, contract) for item, dim in zip(plan.filters, filter_dims, strict=True)
        ]
        sql += " WHERE " + " AND ".join(predicates)
    if group_columns:
        sql += " GROUP BY " + ", ".join(group_columns)
    if plan.order_by_metric is not None:
        sql += f" ORDER BY {plan.order_by_metric} {'DESC' if plan.descending else 'ASC'} NULLS LAST"
        # Ties broken by the group columns, so a top-N answer is the same on every run.
        sql += "".join(f", {column}" for column in group_columns)
    elif group_columns:
        sql += " ORDER BY " + ", ".join(group_columns)
    if plan.limit and plan.limit > 0:
        sql += f" LIMIT {min(plan.limit, max_rows)}"
    return sql  # without a limit of its own, the validator applies the row cap
