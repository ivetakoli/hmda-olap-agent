"""Query planning: the chat model picks metrics, dimensions and filters. It writes no SQL here."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from hmda_olap_agent.llm import LLM, Completion
from hmda_olap_agent.pipeline.retrieve import CorpusItem


class Filter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dimension: str
    op: Literal["=", "!=", "in"]
    values: list[str] = Field(min_length=1)


class QueryPlan(BaseModel):
    """What the model returns. Every field is required, so strict JSON schemas apply."""

    model_config = ConfigDict(extra="forbid")

    intent: Literal["answer", "clarify", "refuse"]
    refusal_reason: Literal["none", "compliance_verdict", "out_of_scope", "not_answerable"]
    message: str | None = Field(description="The clarifying question or the refusal, else null.")
    metric_ids: list[str]
    dimensions: list[str]
    filters: list[Filter]
    order_by_metric: str | None = Field(description="Metric to rank by for top-N questions, else null.")
    descending: bool
    limit: int | None = Field(description="Row count for top-N questions, else null.")
    needs_calculation: bool = Field(
        description="True when the question asks for one figure calculated from several metric values, "
        "such as a difference, a change or a ratio between two years or two groups. Else false."
    )
    assumptions: list[str] = Field(description="Every assumption made about an ambiguous term.")


class SqlDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sql: str


def context_block(items: Sequence[CorpusItem]) -> str:
    return "\n\n".join(f"[{item.id}]\n{item.text}" for item in items)


def make_plan(
    llm: LLM, system: str, question: str, items: Sequence[CorpusItem], dataset_version: str
) -> Completion[QueryPlan]:
    user = (
        f"Dataset version: {dataset_version}\n\n"
        f"Contract items:\n{context_block(items)}\n\n"
        f"Question: {question}"
    )
    return llm.complete("chat", system, user, QueryPlan)


def draft_sql(
    llm: LLM,
    system: str,
    question: str,
    items: Sequence[CorpusItem],
    rejected: tuple[str, str] | None = None,
) -> Completion[SqlDraft]:
    """Free-form path. ``rejected`` is (previous SQL, validator error) for the one repair attempt."""
    user = f"Contract items:\n{context_block(items)}\n\nQuestion: {question}"
    if rejected is not None:
        user += f"\n\nYour previous SQL was rejected.\nSQL: {rejected[0]}\nError: {rejected[1]}\nFix it."
    return llm.complete("chat", system, user, SqlDraft)
