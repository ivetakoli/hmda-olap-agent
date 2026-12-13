"""Retrieval over the contract: a few hundred short items, searched by brute force.

Embeddings are computed once and stored in a Parquet file. Search is cosine similarity
in NumPy. No vector database: the corpus is far too small to need one.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from hmda_contract import Contract
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from hmda_olap_agent.llm import LLM

logger = logging.getLogger(__name__)
TOP_K = 20


class Example(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str
    sql: str


@dataclass(frozen=True)
class CorpusItem:
    id: str
    text: str


def build_corpus(contract: Contract, examples: Sequence[Example]) -> list[CorpusItem]:
    """Every retrievable item: metrics, dimensions, columns, code values, caveats, examples."""
    semantic = contract.semantic
    items = [
        CorpusItem(
            f"metric:{m.id}",
            f"Metric {m.id} ({m.label}). {m.description} SQL: {m.sql}. Grain: {m.grain} "
            f"Dimensions and filters: {', '.join(m.dimensions)}."
            + (f" Must be grouped by {m.share_over}." if m.share_over else ""),
        )
        for m in semantic.metrics
    ]
    items += [
        CorpusItem(f"dimension:{d.name}", f"Dimension {d.name}: {d.description} Column {d.table}.{d.column}.")
        for d in semantic.dimensions
    ]
    for table in contract.data.tables:
        items.append(CorpusItem(f"table:{table.name}", f"Table {table.name}: {table.description}"))
        items += [
            CorpusItem(
                f"column:{table.name}.{c.name}",
                f"Column {table.name}.{c.name} ({c.physical_type}"
                f"{', sensitive' if c.sensitive else ''}): {c.description}",
            )
            for c in table.properties
        ]
    for column, values in contract.code_lists.columns.items():
        items += [
            CorpusItem(f"code:{column}:{code}", f"Value of {column}: {code} means {label}.")
            for code, label in values.items()
        ]
    items += [CorpusItem(f"caveat:{key}", f"Caveat {key}: {text}") for key, text in semantic.caveats.items()]
    items += [
        CorpusItem(f"example:{i}", f"Example question: {e.question}\nSQL: {e.sql}")
        for i, e in enumerate(examples)
    ]
    return items


def _normalise(vectors: NDArray[np.float32]) -> NDArray[np.float32]:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return (vectors / np.where(norms == 0, 1, norms)).astype(np.float32)


@dataclass(frozen=True)
class Index:
    items: tuple[CorpusItem, ...]
    vectors: NDArray[np.float32]  # unit-length rows, aligned with ``items``

    @classmethod
    def build(cls, items: Sequence[CorpusItem], llm: LLM, batch: int = 128) -> Index:
        rows: list[list[float]] = []
        for start in range(0, len(items), batch):
            rows += llm.embed([item.text for item in items[start : start + batch]])
        return cls(tuple(items), _normalise(np.asarray(rows, dtype=np.float32)))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        table = pa.table(
            {
                "id": [item.id for item in self.items],
                "text": [item.text for item in self.items],
                "vector": [row.tolist() for row in self.vectors],
            }
        )
        pq.write_table(table, path)

    @classmethod
    def load(cls, path: Path) -> Index:
        columns = pq.read_table(path).to_pydict()
        items = tuple(CorpusItem(i, t) for i, t in zip(columns["id"], columns["text"], strict=True))
        return cls(items, np.asarray(columns["vector"], dtype=np.float32))

    def search(self, query_vector: Sequence[float], k: int = TOP_K) -> list[CorpusItem]:
        query = _normalise(np.asarray([query_vector], dtype=np.float32))[0]
        scores = self.vectors @ query
        return [self.items[i] for i in np.argsort(-scores)[:k]]


def load_or_build(items: Sequence[CorpusItem], llm: LLM, directory: Path, embedding_model: str) -> Index:
    """Reuse the stored index when the corpus and the embedding model are unchanged."""
    digest = hashlib.sha256(embedding_model.encode())
    for item in items:
        digest.update(item.id.encode() + b"\0" + item.text.encode() + b"\0")
    path = directory / f"index-{digest.hexdigest()[:16]}.parquet"
    if path.exists():
        return Index.load(path)
    logger.info("building retrieval index for %d items", len(items))
    index = Index.build(items, llm)
    index.save(path)
    return index
