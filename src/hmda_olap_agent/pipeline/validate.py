"""Deterministic SQL validation on a real syntax tree. Models propose; this decides.

A query runs only if it is exactly one SELECT built from allowlisted node types,
tables, columns and functions. The validator also rewrites it: a row limit is always
enforced, and any SELECT that touches a sensitive column must return a count and has
groups under the minimum size suppressed.

This is one layer. The query runner re-runs it and then executes inside a locked-down,
read-only DuckDB with no network.
"""

from __future__ import annotations

from dataclasses import dataclass

import sqlglot
from hmda_contract import Contract
from sqlglot import exp
from sqlglot.errors import SqlglotError

MIN_GROUP_SIZE = 30

# Every node type a query may contain, apart from functions (checked by name).
# Anything not listed is rejected, so new SQL features are denied by default.
_ALLOWED_NODES: tuple[type[exp.Expression], ...] = (
    exp.Select, exp.With, exp.CTE, exp.Subquery, exp.Table, exp.TableAlias, exp.Column,
    exp.Identifier, exp.Star, exp.Alias, exp.Literal, exp.Boolean, exp.Null, exp.From,
    exp.Join, exp.Where, exp.Group, exp.Having, exp.Order, exp.Ordered, exp.Limit,
    exp.And, exp.Or, exp.Not, exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.In,
    exp.Between, exp.Is, exp.Like, exp.ILike, exp.Add, exp.Sub, exp.Mul, exp.Div, exp.Mod,
    exp.Neg, exp.Paren, exp.Distinct, exp.Filter, exp.Window, exp.WindowSpec, exp.DataType,
    exp.Tuple, exp.If,  # exp.If is a WHEN branch of CASE
)  # fmt: skip


class SqlRejectedError(ValueError):
    """The query is not allowed to run. The message is safe to show and to feed back."""


@dataclass(frozen=True)
class Policy:
    tables: frozenset[str]
    columns: frozenset[str]
    sensitive_columns: frozenset[str]
    sensitive_tables: frozenset[str]
    functions: frozenset[str]
    max_rows: int = 1000
    min_group_size: int = MIN_GROUP_SIZE

    @classmethod
    def from_contract(cls, contract: Contract, max_rows: int = 1000) -> Policy:
        return cls(
            tables=contract.table_names(),
            columns=contract.column_names(),
            sensitive_columns=contract.sensitive_columns(),
            sensitive_tables=contract.sensitive_tables(),
            functions=contract.semantic.functions,
            max_rows=max_rows,
        )


@dataclass(frozen=True)
class Validated:
    sql: str
    columns: frozenset[str]  # contract columns the query references
    suppressed: bool  # small-group suppression was applied


def _function_name(node: exp.Func) -> str:
    if isinstance(node, exp.Anonymous):
        return str(node.this).lower()
    return node.sql_name().lower()


def _own_select(node: exp.Expression) -> exp.Select | None:
    """The SELECT a node belongs to, not looking through nested SELECTs."""
    parent = node.parent
    while parent is not None and not isinstance(parent, exp.Select):
        parent = parent.parent
    return parent


def _in_aggregate(node: exp.Expression) -> bool:
    """True when the node sits inside an aggregate or a FILTER clause of its own SELECT.

    There it slices a subgroup that the HAVING COUNT(*) floor does not see, as in
    ``COUNT(*) FILTER (WHERE derived_race = ...)`` or ``MAX(CASE WHEN derived_race ...)``.
    """
    parent = node.parent
    while parent is not None and not isinstance(parent, exp.Select):
        if isinstance(parent, exp.AggFunc | exp.Filter):
            return True
        parent = parent.parent
    return False


def _is_plain_count(node: exp.Expression) -> bool:
    inner = node.unalias()
    return isinstance(inner, exp.Count) and isinstance(inner.this, exp.Star)


def _suppress_small_groups(select: exp.Select, minimum: int) -> None:
    if not any(_is_plain_count(projection) for projection in select.expressions):
        raise SqlRejectedError(
            "a query that uses a sensitive column must aggregate and return COUNT(*) in the same SELECT"
        )
    floor = exp.GTE(this=exp.Count(this=exp.Star()), expression=exp.Literal.number(minimum))
    having = select.args.get("having")
    select.set("having", exp.Having(this=exp.and_(having.this, floor) if having else floor))


def validate(sql: str, policy: Policy) -> Validated:
    """Return the safe, rewritten SQL, or raise ``SqlRejectedError``."""
    try:
        statements = sqlglot.parse(sql, read="duckdb")
    except SqlglotError as exc:
        raise SqlRejectedError(f"SQL does not parse: {str(exc).splitlines()[0]}") from exc
    if len(statements) != 1 or statements[0] is None:
        raise SqlRejectedError("exactly one statement is allowed")
    tree = statements[0]
    if not isinstance(tree, exp.Select):
        raise SqlRejectedError(f"only a single SELECT is allowed, not {type(tree).__name__.upper()}")

    cte_names = {cte.alias.lower() for cte in tree.find_all(exp.CTE)}
    aliases = {alias.alias.lower() for alias in tree.find_all(exp.Alias)}
    for table_alias in tree.find_all(exp.TableAlias):
        aliases |= {column.name.lower() for column in table_alias.columns}

    referenced: set[str] = set()
    sensitive: dict[int, exp.Select] = {}
    aggregated_sensitive = False
    for node in tree.walk():
        if isinstance(node, _ALLOWED_NODES):
            pass
        elif isinstance(node, exp.Func):
            name = _function_name(node)
            if name not in policy.functions:
                raise SqlRejectedError(f"function not allowed: {name}")
        else:
            raise SqlRejectedError(f"SQL feature not allowed: {type(node).__name__}")

        if isinstance(node, exp.Table):
            name = node.name.lower()
            if not isinstance(node.this, exp.Identifier) or node.db or node.catalog:
                raise SqlRejectedError("only plain table names are allowed")
            if name not in policy.tables and name not in cte_names:
                raise SqlRejectedError(f"table not allowed: {name}")
            if name in policy.sensitive_tables:
                _mark(sensitive, node)
        elif isinstance(node, exp.Column):
            if isinstance(node.this, exp.Star):
                raise SqlRejectedError("SELECT * is not allowed; name the columns")
            name = node.name.lower()
            if name in policy.columns:
                referenced.add(name)
            elif name not in aliases:
                raise SqlRejectedError(f"column not allowed: {name}")
            if name in policy.sensitive_columns:
                _mark(sensitive, node)
                aggregated_sensitive = aggregated_sensitive or _in_aggregate(node)
        elif isinstance(node, exp.Star) and not isinstance(node.parent, exp.Count):
            raise SqlRejectedError("SELECT * is not allowed; name the columns")
        elif isinstance(node, exp.Join):
            for using in node.args.get("using") or ():
                if using.name.lower() in policy.sensitive_columns:
                    _mark(sensitive, node)
        elif isinstance(node, exp.Select) and node.args.get("into") is not None:
            raise SqlRejectedError("SELECT INTO is not allowed")

    for select in sensitive.values():
        _suppress_small_groups(select, policy.min_group_size)
    if aggregated_sensitive:
        raise SqlRejectedError(
            "a sensitive column may be grouped by or filtered on in WHERE, "
            "not used inside an aggregate or a FILTER clause"
        )

    limit = tree.args.get("limit")
    current = limit.expression if limit else None
    if not (isinstance(current, exp.Literal) and current.is_int and int(current.this) <= policy.max_rows):
        # One row more than the cap: the runner returns max_rows and uses the extra row
        # to tell a result that was cut from one that happened to fit.
        tree = tree.limit(policy.max_rows + 1)
    return Validated(
        sql=tree.sql(dialect="duckdb"), columns=frozenset(referenced), suppressed=bool(sensitive)
    )


def _mark(sensitive: dict[int, exp.Select], node: exp.Expression) -> None:
    select = _own_select(node)
    if select is not None:
        sensitive[id(select)] = select
