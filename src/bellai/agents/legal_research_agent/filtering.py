"""Filtre la recherche avec les niveaux et thèmes du dossier, avec repli progressif.

Choix (étape 2) :
- filtre strict, puis repli si moins de k passages : on retire les thèmes, puis les niveaux ;
- une liste vide veut dire « pas de filtre sur ce champ » (la région inconnue est déjà
  traduite par l'intake en « toutes les régions ») ;
- l'UE et le fédéral sont toujours inclus : ils s'appliquent partout en Belgique ;
- la langue ne filtre pas : le droit applicable dépend du lieu, pas de la langue de
  l'utilisateur (un francophone qui travaille en Flandre relève du décret flamand).
"""

from __future__ import annotations

from collections.abc import Iterable

from chromadb.api.models.Collection import Collection

from .hybrid import CANDIDATES, hybrid_query
from .index import Match, query

TOUJOURS = ("ue", "federal")

# Étiquettes du niveau de filtre réellement utilisé, dans l'ordre du repli.
STRICT = "strict"
SANS_THEMES = "sans_themes"
SANS_FILTRE = "sans_filtre"


def niveaux_filtres(niveaux: Iterable[str]) -> list[str]:
    """Niveaux du contexte, plus UE et fédéral. Liste vide : pas de filtre de niveau."""
    niveaux = [n for n in niveaux if n]
    return list(dict.fromkeys((*TOUJOURS, *niveaux))) if niveaux else []


def _condition_themes(themes: list[str]) -> dict | None:
    if not themes:
        return None
    conditions = [{"themes": {"$contains": theme}} for theme in themes]
    return conditions[0] if len(conditions) == 1 else {"$or": conditions}


def build_where(niveaux: Iterable[str], themes: Iterable[str]) -> dict | None:
    """Filtre Chroma : niveau dans la liste ET au moins un thème commun."""
    conditions = []
    niveaux = niveaux_filtres(niveaux)
    if niveaux:
        conditions.append({"niveau": {"$in": niveaux}})
    condition = _condition_themes(list(dict.fromkeys(t for t in themes if t)))
    if condition:
        conditions.append(condition)
    if not conditions:
        return None
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}


def filtered_query(
    collection: Collection,
    vector: list[float],
    k: int,
    niveaux: Iterable[str],
    themes: Iterable[str],
    question: str | None = None,
    candidates: int = CANDIDATES,
) -> tuple[list[Match], str]:
    """Passages filtrés, complétés par des étapes plus larges s'il en manque.

    Les passages du filtre le plus strict restent en tête ; les étapes suivantes ne font
    que compléter jusqu'à k. Renvoie aussi l'étiquette de l'étape la plus large utilisée.
    Le même vecteur sert à chaque étape : aucun appel d'embedding en plus.
    Avec `question`, chaque étape est une recherche hybride (BM25 + vecteurs, RRF) ;
    sans, une recherche vectorielle seule.
    """
    niveaux, themes = list(niveaux), list(themes)
    etapes = [
        (STRICT, build_where(niveaux, themes)),
        (SANS_THEMES, build_where(niveaux, [])),
        (SANS_FILTRE, None),
    ]
    matches: list[Match] = []
    seen: set[str] = set()
    filtre = STRICT
    previous: object = object()
    for etiquette, where in etapes:
        if where == previous:
            continue  # même filtre que l'étape précédente : inutile de relancer
        previous = where
        filtre = SANS_FILTRE if where is None else etiquette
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
    return matches, filtre
