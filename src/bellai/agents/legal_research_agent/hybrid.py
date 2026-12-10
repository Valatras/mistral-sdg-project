"""Hybrid search: BM25 (rank-bm25) and vectors (Chroma) fused with RRF.

Choices (step 3):
- BM25 with the rank-bm25 library (only dependency: numpy, already present);
- in-memory BM25 index, rebuilt from the active Chroma collection and cached by collection
  name: it always follows the published index, with no extra file;
- 20 candidates per list before fusion, then top_k passages for the model;
- the text indexed by BM25 starts with a metadata header (source, title and article number)
  that is not embedded: "article 37/2" or "CCT n° 109" find the article itself rather than
  the passages that cite it.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence

from chromadb.api.models.Collection import Collection
from rank_bm25 import BM25Okapi

from .documents import Chunk
from .index import Match, _chunk, query

RRF_K = 60
CANDIDATES = 20
ARTICLE_WEIGHT = 3  # repetitions of "article N" in the BM25 header

# Keeps references whole ("37/2", "2014"); splits the rest into words.
_TOKEN = re.compile(r"\d+(?:/\d+)*|[a-z]+")


def tokenize(text: str) -> list[str]:
    """Lowercase, without accents; article numbers such as "37/2" stay whole."""
    text = unicodedata.normalize("NFKD", text.lower())
    return _TOKEN.findall("".join(c for c in text if not unicodedata.combining(c)))


def bm25_text(chunk: Chunk) -> str:
    """Text indexed by BM25: metadata header, then the passage."""
    head = [(chunk.source_id or "").replace("_", " "), chunk.titre or ""]
    if chunk.article:
        head += [f"article {chunk.article}"] * ARTICLE_WEIGHT
    return " ".join([*head, chunk.text])


def matches_where(metadata: dict, where: dict | None) -> bool:
    """Evaluates in Python the subset of the Chroma filter used by filtering.py."""
    if not where:
        return True
    if "$and" in where:
        return all(matches_where(metadata, w) for w in where["$and"])
    if "$or" in where:
        return any(matches_where(metadata, w) for w in where["$or"])
    [(field, condition)] = where.items()
    value = metadata.get(field)
    if not isinstance(condition, dict):
        return value == condition
    [(operator, operand)] = condition.items()
    if operator == "$in":
        return value in operand
    if operator == "$contains":
        return isinstance(value, list) and operand in value
    raise ValueError(f"Unsupported filter operator: {operator}")


class LexicalIndex:
    """BM25 index of the passages of a Chroma collection."""

    def __init__(self, ids: Sequence[str], metadatas: Sequence[dict], documents: Sequence[str]):
        self.chunks = [_chunk(i, m, d) for i, m, d in zip(ids, metadatas, documents, strict=True)]
        self.metadatas = list(metadatas)
        corpus = [tokenize(bm25_text(chunk)) for chunk in self.chunks]
        # BM25Okapi rejects an empty corpus.
        self.bm25 = BM25Okapi(corpus) if corpus else None

    @classmethod
    def from_collection(cls, collection: Collection) -> LexicalIndex:
        data = collection.get(include=["documents", "metadatas"])
        return cls(data["ids"], data["metadatas"], data["documents"])

    def search(self, question: str, n: int, where: dict | None = None) -> list[Match]:
        """The n passages with the best BM25 score among those that pass the filter."""
        tokens = tokenize(question)
        if self.bm25 is None or not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        ranked = sorted(
            (i for i, metadata in enumerate(self.metadatas)
             if scores[i] > 0 and matches_where(metadata, where)),
            key=lambda i: -scores[i],
        )
        return [Match(self.chunks[i], float(scores[i])) for i in ranked[:n]]


_CACHE: dict[str, LexicalIndex] = {}


def lexical_index(collection: Collection) -> LexicalIndex:
    """BM25 index of the collection, built once per process.

    Each ingestion publishes a new collection (unique name): the cache by name never serves a
    stale index. Only the last collection seen is kept.
    """
    index = _CACHE.get(collection.name)
    if index is None:
        _CACHE.clear()
        index = _CACHE[collection.name] = LexicalIndex.from_collection(collection)
    return index


def rrf(rankings: Sequence[Sequence[Match]], k: int = RRF_K) -> list[Match]:
    """Reciprocal Rank Fusion: sum of 1 / (k + rank); the returned score is that total.

    Ties (frequent when two lists swap their first passages) are broken by the rank in the
    first list, then in the second, etc.
    """
    scores: dict[str, float] = {}
    ranks: dict[str, list[float]] = {}
    chunks: dict[str, Chunk] = {}
    for position, ranking in enumerate(rankings):
        for rank, match in enumerate(ranking, 1):
            id_ = match.chunk.id
            scores[id_] = scores.get(id_, 0.0) + 1.0 / (k + rank)
            ranks.setdefault(id_, [math.inf] * len(rankings))[position] = rank
            chunks.setdefault(id_, match.chunk)
    order = sorted(scores, key=lambda id_: (-round(scores[id_], 12), ranks[id_]))
    return [Match(chunks[id_], scores[id_]) for id_ in order]


def hybrid_query(
    collection: Collection,
    question: str,
    vector: list[float],
    k: int,
    where: dict | None = None,
    candidates: int = CANDIDATES,
) -> list[Match]:
    """Fuses the BM25 and vector candidates (same filter) and keeps the first k.

    BM25 is passed first: on a tie, the exact term match wins.
    """
    n = max(candidates, k)
    dense = query(collection, vector, n, where)
    lexical = lexical_index(collection).search(question, n, where)
    return rrf([lexical, dense])[:k]
