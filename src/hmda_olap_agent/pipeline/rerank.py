"""Reranking: a dedicated model scores each candidate against the question.

It returns scores only, so it cannot add text. It affects quality, not safety, so on
failure the pipeline keeps the retrieval order and records the fallback.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from hmda_olap_agent.llm import LLM
from hmda_olap_agent.pipeline.retrieve import CorpusItem

logger = logging.getLogger(__name__)
KEEP = 6


def rerank(
    llm: LLM, instruction: str, question: str, candidates: Sequence[CorpusItem], keep: int = KEEP
) -> tuple[list[CorpusItem], bool]:
    """Return the best ``keep`` candidates and whether the reranker fell back."""
    # ponytail: OpenRouter's rerank endpoint documents no instruction field, so the
    # instruction rides in the query, in the "Instruct / Query" form Qwen3 rerankers expect.
    query = f"Instruct: {instruction.strip()}\nQuery: {question}"
    try:
        scores = llm.rerank(query, [item.text for item in candidates])
        if len(scores) != len(candidates):
            raise ValueError("reranker returned the wrong number of scores")
    except Exception as exc:  # fail open on anything, by design
        logger.warning("reranker failed open: %s", type(exc).__name__)
        return list(candidates[:keep]), True
    ranked = sorted(zip(scores, range(len(candidates)), strict=True), key=lambda pair: (-pair[0], pair[1]))
    return [candidates[index] for _, index in ranked[:keep]], False
