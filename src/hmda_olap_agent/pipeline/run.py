"""The fixed pipeline: guard, retrieve, rerank, plan, validate, execute, answer."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from hmda_contract import Contract, load_contract
from pydantic import BaseModel

from hmda_olap_agent import prompts
from hmda_olap_agent.config import Settings
from hmda_olap_agent.llm import LLM
from hmda_olap_agent.pipeline import answer as answering
from hmda_olap_agent.pipeline import guard
from hmda_olap_agent.pipeline.compile import NotCompilableError, compile_plan
from hmda_olap_agent.pipeline.plan import QueryPlan, draft_sql, make_plan
from hmda_olap_agent.pipeline.rerank import rerank
from hmda_olap_agent.pipeline.retrieve import CorpusItem, Index, build_corpus, load_or_build
from hmda_olap_agent.pipeline.validate import Policy, SqlRejectedError, Validated, validate
from hmda_olap_agent.runner_client import QueryResult, Runner, RunnerQueryError
from hmda_olap_agent.tracing import Status, Trace, TraceWriter

logger = logging.getLogger(__name__)

BLOCKED = "I can only help with questions about the HMDA mortgage data, so I did not process this request."
FAILED = "I could not produce a query that is allowed to run for this question. Try rephrasing it."
UNAVAILABLE = "Something went wrong while answering. No data was returned. Please try again."


class AskResponse(BaseModel):
    trace_id: str
    status: Status
    answer: str
    assumptions: list[str] = []
    sql: str | None = None
    columns: list[str] = []
    rows: list[list[Any]] = []
    definitions: list[str] = []
    caveats: list[str] = []
    dataset_version: str | None = None
    contract_version: str
    trace: Trace


@dataclass
class Pipeline:
    settings: Settings
    llm: LLM
    runner: Runner
    contract: Contract
    policy: Policy
    corpus: list[CorpusItem]
    index: Index | None
    traces: TraceWriter

    @classmethod
    def create(cls, settings: Settings, llm: LLM, runner: Runner) -> Pipeline:
        contract = load_contract()
        corpus = build_corpus(contract, prompts.examples())
        index = None
        if settings.retrieval_mode != "none":
            index = load_or_build(corpus, llm, settings.state_dir / "index", settings.embedding_model)
        return cls(
            settings=settings,
            llm=llm,
            runner=runner,
            contract=contract,
            policy=Policy.from_contract(contract, settings.max_rows),
            corpus=corpus,
            index=index,
            traces=TraceWriter(settings.state_dir / "traces", settings.trace_retention_days),
        )

    def ask(self, question: str) -> AskResponse:
        trace = Trace(
            question=question,
            models=self.settings.model_ids(),
            contract_version=self.contract.version,
            prompt_version=prompts.version(),
        )
        response = AskResponse(
            trace_id=trace.trace_id, status="failed", answer=UNAVAILABLE,
            contract_version=self.contract.version, trace=trace,
        )  # fmt: skip
        try:
            self._run(question, trace, response)
        except Exception as exc:  # the request must end in a plain message and a trace, never a 500
            logger.exception("pipeline failed", extra={"trace_id": trace.trace_id})
            trace.error = f"{type(exc).__name__}: {exc}"[:500]
            response.status, response.answer = "failed", UNAVAILABLE
        trace.status, trace.answer = response.status, response.answer
        self.traces.write(trace)
        return response

    def _run(self, question: str, trace: Trace, response: AskResponse) -> None:
        with trace.stage("guard"):
            verdict = guard.check(self.llm, prompts.load("guard_policy.md"), question)
        trace.guard = verdict
        trace.add_tokens(verdict.input_tokens, verdict.output_tokens)
        if verdict.blocked:
            response.status, response.answer = "blocked", BLOCKED
            return

        items = self._select_items(question, trace)
        version = self.runner.version()
        trace.dataset_version = response.dataset_version = version.dataset_version

        with trace.stage("plan"):
            planned = make_plan(self.llm, prompts.load("plan.md"), question, items, version.dataset_version)
        trace.add_tokens(planned.input_tokens, planned.output_tokens)
        plan = trace.plan = planned.value
        response.assumptions = plan.assumptions
        if plan.intent != "answer":
            response.status = "clarify" if plan.intent == "clarify" else "refused"
            response.answer = plan.message or "I cannot answer that from this data."
            response.caveats = answering.caveats_for_unanswered(self.contract, plan, question)
            return

        outcome = self._query(question, items, plan, trace)
        if outcome is None:
            response.status, response.answer = "failed", FAILED
            return
        validated, result = outcome
        compiled_plan = plan if trace.path == "compiled" else None
        # The runner flags a cut result. The length check also covers an API cap below the runner's.
        cap = self.settings.max_rows
        trace.truncated = result.truncated or len(result.rows) > cap
        rows = result.rows[:cap]
        response.sql, response.columns, response.rows = validated.sql, result.columns, rows
        response.definitions = answering.definitions_for(compiled_plan, self.contract)
        response.caveats = answering.caveats_for(
            self.contract, validated.columns, compiled_plan, version.quality_warnings
        )
        if (
            trace.truncated
        ):  # said by code, and passed to the model so it does not describe a partial result as whole
            response.caveats.append(answering.TRUNCATED.format(shown=len(rows)))
        with trace.stage("answer"):
            worded = answering.write_answer(
                self.llm, prompts.load("answer.md"), question, validated.sql,
                result.columns, rows, response.caveats, validated.suppressed,
            )  # fmt: skip
        trace.add_tokens(worded.input_tokens, worded.output_tokens)
        response.status, response.answer = "answered", worded.value.text

    def _select_items(self, question: str, trace: Trace) -> list[CorpusItem]:
        if self.index is None:  # the contract is small enough to send whole
            return self.corpus
        with trace.stage("retrieve"):
            candidates = self.index.search(self.llm.embed([question])[0])
        trace.retrieved_ids = [item.id for item in candidates]
        if self.settings.retrieval_mode == "retrieval":
            return candidates
        with trace.stage("rerank"):
            kept, trace.rerank_fallback = rerank(
                self.llm, prompts.load("rerank_instruction.md"), question, candidates
            )
        trace.reranked_ids = [item.id for item in kept]
        return kept

    def _query(
        self, question: str, items: list[CorpusItem], plan: QueryPlan, trace: Trace
    ) -> tuple[Validated, QueryResult] | None:
        """Get SQL from the compiler or the model, then validate and run it. One repair attempt."""
        sql_prompt = prompts.load("sql.md")
        try:
            if self.settings.sql_path == "free_form":
                raise NotCompilableError("free-form path forced by configuration")
            sql = compile_plan(plan, self.contract, self.settings.max_rows)
            trace.path = "compiled"
        except NotCompilableError:
            trace.path = "free_form"
            with trace.stage("sql"):
                draft = draft_sql(self.llm, sql_prompt, question, items)
            trace.add_tokens(draft.input_tokens, draft.output_tokens)
            sql = draft.value.sql

        for attempt in (1, 2):
            trace.sql = sql
            try:
                with trace.stage("validate"):
                    validated = validate(sql, self.policy)
                trace.sql = validated.sql
                with trace.stage("execute"):
                    result = self.runner.query(validated.sql)
            except (SqlRejectedError, RunnerQueryError) as exc:
                trace.validator.ok, trace.validator.error = False, str(exc)[:500]
                if attempt == 2:
                    return None
                trace.validator.repaired = True
                trace.path = "free_form"  # the model writes the repair: compiled definitions no longer apply
                with trace.stage("sql"):
                    draft = draft_sql(self.llm, sql_prompt, question, items, rejected=(sql, str(exc)))
                trace.add_tokens(draft.input_tokens, draft.output_tokens)
                sql = draft.value.sql
            else:
                trace.validator.ok, trace.row_count = True, len(result.rows)
                return validated, result
        return None
