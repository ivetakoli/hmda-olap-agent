"""Versioned prompt files. A prompt change is a code change and goes through the evals."""

from __future__ import annotations

import hashlib
from functools import cache
from importlib import resources

import yaml

from hmda_olap_agent.pipeline.retrieve import Example

_FILES = ("guard_policy.md", "plan.md", "sql.md", "answer.md", "rerank_instruction.md", "examples.yaml")


@cache
def load(name: str) -> str:
    return resources.files(__name__).joinpath(name).read_text(encoding="utf-8")


@cache
def examples() -> tuple[Example, ...]:
    return tuple(Example.model_validate(row) for row in yaml.safe_load(load("examples.yaml")))


@cache
def version() -> str:
    """A short hash over every prompt file, recorded in each trace."""
    digest = hashlib.sha256()
    for name in _FILES:
        digest.update(load(name).encode())
    return digest.hexdigest()[:12]
