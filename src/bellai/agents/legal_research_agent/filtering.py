"""Filters the search with the case file's levels and themes, with a progressive fallback.

Choices (step 2):
- strict filter, then fallback if fewer than k passages: drop the themes, then the levels;
- an empty list means "no filter on this field" (an unknown region is already turned by the
  intake into "all regions");
- EU and federal law are always included: they apply everywhere in Belgium;
- language does not filter: the applicable law depends on the place, not on the user's
  language (a French speaker working in Flanders falls under the Flemish decree).
"""

from __future__ import annotations

from collections.abc import Iterable

from chromadb.api.models.Collection import Collection

from .hybrid import CANDIDATES, hybrid_query
from .index import Match, query

ALWAYS = ("ue", "federal")

# Labels of the filter stage actually used, in fallback order (values stay in French).
STRICT = "strict"
WITHOUT_THEMES = "sans_themes"
NO_FILTER = "sans_filtre"


def filter_levels(levels: Iterable[str]) -> list[str]:
    """Context levels, plus EU and federal. Empty list: no level filter."""
    levels = [level for level in levels if level]
    return list(dict.fromkeys((*ALWAYS, *levels))) if levels else []


def _themes_condition(themes: list[str]) -> dict | None:
    if not themes:
        return None
    conditions = [{"themes": {"$contains": theme}} for theme in themes]
    return conditions[0] if len(conditions) == 1 else {"$or": conditions}


def build_where(levels: Iterable[str], themes: Iterable[str]) -> dict | None:
    """Chroma filter: level in the list AND at least one shared theme."""
    conditions = []
    levels = filter_levels(levels)
    if levels:
        conditions.append({"niveau": {"$in": levels}})
    condition = _themes_condition(list(dict.fromkeys(t for t in themes if t)))
    if condition:
        conditions.append(condition)
    if not conditions:
        return None
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}


def filtered_query(
    collection: Collection,
    vector: list[float],
    k: int,
    levels: Iterable[str],
    themes: Iterable[str],
    question: str | None = None,
    candidates: int = CANDIDATES,
) -> tuple[list[Match], str]:
    """Filtered passages, completed by wider stages if some are missing.

    Passages from the strictest filter stay first; the following stages only fill up to k.
    Also returns the label of the widest stage used.
    The same vector is used at each stage: no extra embedding call.
    With `question`, each stage is a hybrid search (BM25 + vectors, RRF); without it, a
    vector-only search.
    """
    levels, themes = list(levels), list(themes)
    stages = [
        (STRICT, build_where(levels, themes)),
        (WITHOUT_THEMES, build_where(levels, [])),
        (NO_FILTER, None),
    ]
    matches: list[Match] = []
    seen: set[str] = set()
    filter_stage = STRICT
    previous: object = object()
    for label, where in stages:
        if where == previous:
            continue  # same filter as the previous stage: no point running it again
        previous = where
        filter_stage = NO_FILTER if where is None else label
        found = (
            hybrid_query(collection, question, vector, k, where, candidates)
            if question else query(collection, vector, k, where)
        )
        for match in found:
            if match.chunk.id not in seen and len(matches) < k:
                seen.add(match.chunk.id)
                matches.append(match)
        if len(matches) >= k:
            break
    return matches, filter_stage
