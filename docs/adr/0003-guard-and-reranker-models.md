# 3. Guard and reranker models

Status: accepted, pending the evals.

## Decision

- Guard: `openai/gpt-oss-safeguard-20b` through OpenRouter. The written policy is the
  system message; the question is the user message; the reply is structured
  (`violation`, `category`, `rationale`).
- Reranker: `qwen/qwen3-reranker-8b` through OpenRouter's rerank endpoint.

Both are set by environment variables and sit behind one interface (`llm.LLM`).

## Why

A safeguard model is built to apply a written policy, which keeps the policy a
versioned file. A dedicated reranker returns scores only, so it cannot add text to
the prompt.

## What is not assumed

- **The guard is not the boundary.** LLM guards can be bypassed, and one independent
  study reported low detection accuracy for safeguard models on professional-task
  prompts. Safety rests on the validator and the runner. The guard fails closed.
- **Neither model is assumed to help.** The eval repo measures guard recall against
  its false-positive rate, and runs the retrieval ablation. The contract is small
  enough to fit in the prompt whole, so retrieval and reranking stay only if the
  ablation says so.

## Consequences

Each model is served by a single provider on OpenRouter, so an outage there blocks
every request (guard) or degrades quality (reranker, which fails open).
