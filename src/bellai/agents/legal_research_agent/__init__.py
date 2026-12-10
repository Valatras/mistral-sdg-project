"""Local document retrieval and grounded answers for legal research."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .answer import generate_answer
from .documents import Chunk
from .filtering import filtered_query
from .hybrid import CANDIDATES
from .index import DEFAULT_INDEX, Embed, embed_questions, load_index

if TYPE_CHECKING:
    from ..intake_agent.rag_context import ContexteRAG


@dataclass(frozen=True)
class ResearchFinding:
    question: str
    answer: str
    sources: dict[str, Chunk]
    # Étape de filtre atteinte : strict, sans_themes ou sans_filtre (voir filtering.py).
    filtre: str = "strict"


def research(
    context: ContexteRAG,
    *,
    embedding_model: str,
    embed: Embed,
    chat: Callable[[str, str], str],
    index: Path = DEFAULT_INDEX,
    top_k: int = 5,
    candidates: int = CANDIDATES,
) -> list[ResearchFinding]:
    """Return a grounded finding per distinct, nonempty query."""
    if top_k < 1:
        raise ValueError("Provide a positive top-k.")
    queries = dict.fromkeys(query.strip() for query in context["requetes"] if query.strip())
    if not queries:
        return []

    collection = load_index(index, embedding_model)
    findings = []
    # Recherche hybride (BM25 + vecteurs, RRF) filtrée sur les niveaux et thèmes du dossier ;
    # la langue ne sert qu'à la réponse.
    niveaux, themes = context.get("niveaux", []), context.get("themes", [])
    vectors = embed_questions(list(queries), embed)
    for question, vector in zip(queries, vectors, strict=True):
        matches, filtre = filtered_query(
            collection, vector, top_k, niveaux, themes, question=question, candidates=candidates
        )
        answer, sources = generate_answer(question, matches, chat, language=context["langue"])
        findings.append(ResearchFinding(question, answer, sources, filtre))
    return findings


def research_with_mistral(
    context: ContexteRAG, *, index: Path = DEFAULT_INDEX, top_k: int = 5
) -> list[ResearchFinding]:
    """research() avec les modèles Mistral du projet (CLI de l'intake et serveur web)."""
    from ...config import LEGAL_RESEARCH_MODEL, Models

    models = Models(chat_model=LEGAL_RESEARCH_MODEL)
    return research(
        context, embedding_model=models.embedding_model,
        embed=models.embed, chat=models.chat, index=index, top_k=top_k,
    )
