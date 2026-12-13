"""Guard: a safety model applies the written policy to the question. It fails closed.

This is one layer, not the boundary. LLM guards can be bypassed, so safety rests on
the validator and the query runner.
"""

from __future__ import annotations

import logging
from typing import Literal

from pydantic import BaseModel, ConfigDict

from hmda_olap_agent.llm import LLM

logger = logging.getLogger(__name__)


class GuardVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    violation: Literal[0, 1]
    category: Literal["injection", "out_of_scope", "abuse", "none"]
    rationale: str


class GuardResult(BaseModel):
    blocked: bool
    verdict: GuardVerdict | None = None
    error: str | None = None
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0


def check(llm: LLM, policy: str, question: str) -> GuardResult:
    """Classify the question. An error, a timeout or an invalid reply blocks the request."""
    try:
        completion = llm.complete("guard", policy, question, GuardVerdict)
    except Exception as exc:  # fail closed on anything, by design
        logger.warning("guard failed closed: %s", type(exc).__name__)
        return GuardResult(blocked=True, error=type(exc).__name__)
    verdict = completion.value
    return GuardResult(
        blocked=verdict.violation == 1,
        verdict=verdict,
        model=completion.model,
        input_tokens=completion.input_tokens,
        output_tokens=completion.output_tokens,
    )
