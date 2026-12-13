"""Answer: the model words the result; code appends the SQL, definitions and caveats."""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Sequence
from typing import Any

from hmda_contract import Contract
from pydantic import BaseModel, ConfigDict

from hmda_olap_agent.llm import LLM, Completion
from hmda_olap_agent.pipeline.plan import QueryPlan

MAX_ROWS_TO_MODEL = 50
NO_ROWS = "The query returned no rows."
TRUNCATED = "Only the first {shown:,} rows are shown. The full result has more rows, so it is incomplete."
SUPPRESSED = " Groups with fewer than 30 records are suppressed, which can leave nothing to show."


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str


# Words that mark a question as touching a protected attribute or fair lending. Used only
# to decide whether a question that was NOT answered still gets the fair-lending caveat.
# A false match costs one extra caveat line; a miss leaves a sensitive refusal without it.
_SENSITIVE_TOPIC = re.compile(
    r"\b(race|races|racial|racist|ethnic\w*|hispanic|latino|latina|black|white|asian|minorit\w*|"
    r"sex|gender|women|woman|men|man|female|male|age|aged|older|younger|elderly|"
    r"discriminat\w*|redlin\w*|bias\w*|unfair\w*|fair|protected)\b",
    re.IGNORECASE,
)


def rows_as_data(columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """Result rows as CSV inside a delimiter, so values are read as data, not instructions."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(columns)
    writer.writerows(rows[:MAX_ROWS_TO_MODEL])
    note = f"\n({len(rows) - MAX_ROWS_TO_MODEL} more rows not shown)" if len(rows) > MAX_ROWS_TO_MODEL else ""
    return f"<data>\n{buffer.getvalue().strip()}\n</data>{note}"


def write_answer(
    llm: LLM,
    system: str,
    question: str,
    sql: str,
    columns: Sequence[str],
    rows: Sequence[Sequence[Any]],
    caveats: Sequence[str],
    suppressed: bool,
) -> Completion[Answer]:
    if not rows:  # nothing to word, so no model call and nothing to hallucinate
        return Completion(Answer(text=NO_ROWS + (SUPPRESSED if suppressed else "")), model="none")
    user = (
        f"Question: {question}\n\nSQL that was run:\n{sql}\n\n"
        f"Result rows:\n{rows_as_data(columns, rows)}\n\n"
        "Caveats that apply:\n" + "\n".join(f"- {caveat}" for caveat in caveats)
    )
    return llm.complete("chat", system, user, Answer)


def definitions_for(plan: QueryPlan | None, contract: Contract) -> list[str]:
    """Metric definitions the answer relies on, taken from the contract."""
    if plan is None:
        return []
    known = {m.id: m for m in contract.semantic.metrics}
    return [f"{known[m].label}: {known[m].description}" for m in plan.metric_ids if m in known]


def caveats_for(
    contract: Contract,
    sql_columns: frozenset[str],
    plan: QueryPlan | None,
    quality_warnings: Sequence[str] = (),
) -> list[str]:
    """Required caveats, decided by code from what the query actually touched."""
    semantic = contract.semantic
    keys: list[str] = []
    if plan is not None:
        known = {m.id: m for m in semantic.metrics}
        keys += [
            key for metric_id in plan.metric_ids if metric_id in known for key in known[metric_id].caveats
        ]
    keys += [key for dim in semantic.dimensions if dim.column in sql_columns for key in dim.caveats]
    if sql_columns & contract.sensitive_columns():
        keys += ["fair_lending", "small_cells"]
    if {"loan_amount", "loan_amount_sum"} & sql_columns:
        keys.append("loan_amount_midpoint")
    if "interest_rate" in sql_columns:
        keys.append("exempt_values")
    texts = [semantic.caveats[key] for key in dict.fromkeys(keys)]
    return texts + [f"Data quality warning for this dataset version: {w}" for w in quality_warnings]


def caveats_for_unanswered(contract: Contract, plan: QueryPlan, question: str) -> list[str]:
    """Caveats for a clarifying question or a refusal, where no SQL ran.

    Code decides, from three signals, so the caveat does not depend on how the model
    labelled its refusal: the model called it a compliance verdict, the plan names a
    sensitive dimension, or the question itself mentions a protected attribute.
    """
    sensitive = contract.sensitive_columns()
    used = {*plan.dimensions, *(item.dimension for item in plan.filters)}
    names_sensitive = any(d.name in used and d.column in sensitive for d in contract.semantic.dimensions)
    if plan.refusal_reason == "compliance_verdict" or names_sensitive or _SENSITIVE_TOPIC.search(question):
        return [contract.semantic.caveats["fair_lending"]]
    return []
