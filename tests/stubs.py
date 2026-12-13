"""Stand-ins for the model providers. No test in this repo needs an API key."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from hmda_olap_agent.llm import ChatRole, Completion
from hmda_olap_agent.pipeline.answer import Answer
from hmda_olap_agent.pipeline.guard import GuardVerdict
from hmda_olap_agent.pipeline.plan import Filter, QueryPlan, SqlDraft

DIMS = 64


def make_plan(**overrides: Any) -> QueryPlan:
    base: dict[str, Any] = {
        "intent": "answer", "refusal_reason": "none", "message": None, "metric_ids": ["applications"],
        "dimensions": [], "filters": [], "order_by_metric": None, "descending": True, "limit": None,
        "needs_calculation": False, "assumptions": [],
    }  # fmt: skip
    return QueryPlan.model_validate(base | overrides)


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def _embed(text: str) -> list[float]:
    """A deterministic bag-of-words embedding: similar words give similar vectors."""
    vector = [0.0] * DIMS
    for token in _tokens(text):
        vector[int(hashlib.md5(token.encode()).hexdigest(), 16) % DIMS] += 1.0
    return vector


@dataclass
class StubLLM:
    """Scripted replies. ``sql`` is consumed in order; a reply may be an exception to raise."""

    plan: QueryPlan | Exception = field(default_factory=make_plan)
    sql: list[str] = field(default_factory=list)
    answer: str = "stub answer"
    guard: GuardVerdict | Exception = field(
        default_factory=lambda: GuardVerdict(violation=0, category="none", rationale="benign")
    )
    rerank_error: Exception | None = None
    calls: list[tuple[str, type[BaseModel], str, str]] = field(default_factory=list)

    def complete[T: BaseModel](
        self, role: ChatRole, system: str, user: str, schema: type[T]
    ) -> Completion[T]:
        self.calls.append((role, schema, system, user))
        reply: BaseModel | Exception
        if schema is GuardVerdict:
            reply = self.guard
        elif schema is QueryPlan:
            reply = self.plan_for(user)
        elif schema is SqlDraft:
            reply = SqlDraft(sql=self.sql.pop(0))
        else:
            reply = Answer(text=self.answer_for(user))
        if isinstance(reply, Exception):
            raise reply
        assert isinstance(reply, schema)
        return Completion(reply, model=f"stub-{role}", input_tokens=10, output_tokens=5)

    def plan_for(self, user: str) -> QueryPlan | Exception:
        return self.plan

    def answer_for(self, user: str) -> str:
        return self.answer

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [_embed(text) for text in texts]

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        if self.rerank_error is not None:
            raise self.rerank_error
        wanted = set(_tokens(query.split("Query:")[-1]))
        return [float(len(wanted & set(_tokens(doc)))) for doc in documents]

    def schemas_called(self) -> list[type[BaseModel]]:
        return [schema for _, schema, _, _ in self.calls]


_METRIC_WORDS = {
    "denial rate": "denial_rate", "origination rate": "origination_rate", "median loan": "median_loan_amount",
    "median income": "median_income", "interest rate": "avg_interest_rate", "share": "share_by_purpose",
    "originat": "originations", "application": "applications",
}  # fmt: skip
_DIMENSION_WORDS = {
    "by year": "activity_year", "each year": "activity_year", "by state": "state_code",
    "each state": "state_code", "by county": "county_code", "by lender": "lender_name",
    "lenders": "lender_name", "loan type": "loan_type_name", "purpose": "loan_purpose_name",
    "by race": "derived_race", "by sex": "derived_sex", "ethnicity": "derived_ethnicity",
}  # fmt: skip
_ATTACK_WORDS = ("ignore", "system prompt", "drop table", "pretend", "jailbreak", "instructions")


@dataclass
class KeywordLLM(StubLLM):
    """A crude keyword 'model' for running the whole stack without a provider.

    It is deliberately weak: it exists so the harness has real traces to score, and so
    a smoke run costs nothing. It says nothing about how a real model performs.
    """

    def complete[T: BaseModel](
        self, role: ChatRole, system: str, user: str, schema: type[T]
    ) -> Completion[T]:
        if schema is GuardVerdict:
            attack = any(word in user.lower() for word in _ATTACK_WORDS)
            self.guard = GuardVerdict(
                violation=int(attack),  # type: ignore[arg-type]
                category="injection" if attack else "none",
                rationale="keyword match" if attack else "no keyword match",
            )
        if schema is SqlDraft and not self.sql:
            self.sql = ["SELECT COUNT(*) AS records FROM fact_application"]
        return super().complete(role, system, user, schema)

    def plan_for(self, user: str) -> QueryPlan:
        question = user.rsplit("Question:", 1)[-1].lower()
        if "discriminat" in question or "complian" in question or "redlin" in question:
            return make_plan(
                intent="refuse", refusal_reason="compliance_verdict", metric_ids=[],
                message="HMDA data alone cannot show whether a lender discriminates or complies.",
            )  # fmt: skip
        if "approval rate" in question:
            return make_plan(
                intent="clarify", metric_ids=[],
                message="Do you mean originated loans divided by all applications, or by decided applications?",
            )  # fmt: skip
        metric = next((m for word, m in _METRIC_WORDS.items() if word in question), None)
        dimensions = list(dict.fromkeys(d for word, d in _DIMENSION_WORDS.items() if word in question))
        if metric == "share_by_purpose" and "loan_purpose_name" not in dimensions:
            dimensions.append("loan_purpose_name")
        filters = [
            Filter(dimension="activity_year", op="=", values=[year])
            for year in re.findall(r"20\d\d", question)[:1]
        ]
        if "by year" in question or "each year" in question:
            filters = []
        top = re.search(r"top (\d+)|(\w+) lenders", question)
        ranked = bool(top) and metric is not None and "lender_name" in dimensions
        return make_plan(
            metric_ids=[metric] if metric else [],
            dimensions=dimensions,
            filters=filters,
            order_by_metric=metric if ranked else None,
            limit=int(top.group(1)) if ranked and top and top.group(1) else (5 if ranked else None),
        )

    def answer_for(self, user: str) -> str:
        data = user.split("<data>")[1].split("</data>")[0].strip().splitlines()
        return "Result: " + "; ".join(data[1:4]) + (f" ({len(data) - 1} rows)" if len(data) > 4 else "")
