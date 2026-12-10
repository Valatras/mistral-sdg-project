"""Recherche hybride : BM25 (rank-bm25) et vecteurs (Chroma) fusionnés par RRF.

Choix (étape 3) :
- BM25 avec la bibliothèque rank-bm25 (seule dépendance : numpy, déjà présent) ;
- index BM25 en mémoire, reconstruit depuis la collection Chroma active et gardé en cache
  par nom de collection : il suit toujours l'index publié, sans fichier en plus ;
- 20 candidats par liste avant fusion, puis top_k passages pour le modèle ;
- le texte indexé par BM25 commence par un en-tête de métadonnées (source, titre et
  numéro d'article), qui n'est pas embeddé : « article 37/2 » ou « CCT n° 109 » trouvent
  l'article lui-même plutôt que les passages qui le citent.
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
ARTICLE_WEIGHT = 3  # répétitions de « article N » dans l'en-tête BM25

# Garde les références entières : « 37/2 », « 2014 » ; sépare le reste en mots.
_TOKEN = re.compile(r"\d+(?:/\d+)*|[a-z]+")


def tokenize(text: str) -> list[str]:
    """Minuscules, sans accents ; les numéros d'article comme « 37/2 » restent entiers."""
    text = unicodedata.normalize("NFKD", text.lower())
    return _TOKEN.findall("".join(c for c in text if not unicodedata.combining(c)))


def bm25_text(chunk: Chunk) -> str:
    """Texte indexé par BM25 : en-tête de métadonnées, puis le passage."""
    head = [(chunk.source_id or "").replace("_", " "), chunk.titre or ""]
    if chunk.article:
        head += [f"article {chunk.article}"] * ARTICLE_WEIGHT
    return " ".join([*head, chunk.text])


def matches_where(metadata: dict, where: dict | None) -> bool:
    """Évalue en Python le sous-ensemble du filtre Chroma utilisé par filtering.py."""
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
    """Index BM25 des passages d'une collection Chroma."""

    def __init__(self, ids: Sequence[str], metadatas: Sequence[dict], documents: Sequence[str]):
        self.chunks = [_chunk(i, m, d) for i, m, d in zip(ids, metadatas, documents, strict=True)]
        self.metadatas = list(metadatas)
        corpus = [tokenize(bm25_text(chunk)) for chunk in self.chunks]
        # BM25Okapi refuse un corpus vide.
        self.bm25 = BM25Okapi(corpus) if corpus else None

    @classmethod
    def from_collection(cls, collection: Collection) -> LexicalIndex:
        data = collection.get(include=["documents", "metadatas"])
        return cls(data["ids"], data["metadatas"], data["documents"])

    def search(self, question: str, n: int, where: dict | None = None) -> list[Match]:
        """Les n passages au meilleur score BM25 parmi ceux qui passent le filtre."""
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
    """Index BM25 de la collection, construit une fois par processus.

    Chaque ingestion publie une nouvelle collection (nom unique) : le cache par nom ne sert
    jamais un index périmé. On ne garde que la dernière collection vue.
    """
    index = _CACHE.get(collection.name)
    if index is None:
        _CACHE.clear()
        index = _CACHE[collection.name] = LexicalIndex.from_collection(collection)
    return index


def rrf(rankings: Sequence[Sequence[Match]], k: int = RRF_K) -> list[Match]:
    """Reciprocal Rank Fusion : somme de 1 / (k + rang) ; le score rendu est ce total.

    Ex aequo (fréquents quand deux listes inversent leurs premiers passages) : le rang dans
    la première liste départage, puis celui de la deuxième, etc.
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
    """Fusionne les candidats BM25 et vectoriels (même filtre) et garde les k premiers.

    BM25 est passé en premier : à égalité, la correspondance exacte des termes l'emporte.
    """
    n = max(candidates, k)
    dense = query(collection, vector, n, where)
    lexical = lexical_index(collection).search(question, n, where)
    return rrf([lexical, dense])[:k]
