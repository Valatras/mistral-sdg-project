"""Persist passage embeddings and search them with local Chroma."""

import hashlib
import json
import math
import os
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple
from uuid import uuid4

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from chromadb.errors import ChromaError, NotFoundError

from .documents import Chunk

Embed = Callable[[list[str]], list[list[float]]]
DEFAULT_INDEX = Path(".bellai/chroma")
COLLECTION_PREFIX = "passages-"
BATCH = 32
# Champs de Chunk copiés tels quels dans les métadonnées Chroma (None et listes vides omis).
_FIELDS = ("chunk_id", "source_id", "article", "version_date", "niveau", "langue", "page_fin", "titre")


class Match(NamedTuple):
    chunk: Chunk
    score: float


def chunk_metadata(chunk: Chunk) -> dict:
    """Métadonnées Chroma d’un passage. Chroma refuse None et les listes vides."""
    metadata: dict = {"source": chunk.source}
    if chunk.page is not None:
        metadata["page"] = chunk.page
    metadata.update((name, getattr(chunk, name)) for name in _FIELDS if getattr(chunk, name) is not None)
    if chunk.themes:
        metadata["themes"] = list(chunk.themes)
    return metadata


def _chunk(id_: str, metadata: dict, document: str) -> Chunk:
    return Chunk(
        id_, metadata["source"], metadata.get("page"), document,
        **{name: metadata.get(name) for name in _FIELDS},
        themes=tuple(metadata.get("themes") or ()),
    )


def _validate_vectors(vectors: list[list[float]], count: int) -> None:
    if len(vectors) != count or any(
        not vector or not (0 < math.hypot(*vector) < math.inf) for vector in vectors
    ):
        raise ValueError("Invalid embedding response.")


def _active_collection(path: Path, client: ClientAPI) -> Collection | None:
    try:
        name = (path / "active").read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    try:
        return client.get_collection(name, embedding_function=None)
    except NotFoundError:
        raise ValueError("The active Chroma collection is missing. Run bellai ingest.") from None


def load_index(path: Path, model: str) -> Collection:
    if not (path / "active").is_file():
        raise ValueError(f"No Chroma index at {path}. Run bellai ingest first.")
    collection = _active_collection(path, chromadb.PersistentClient(path=str(path.resolve())))
    if collection is None:
        raise ValueError(f"No Chroma index at {path}. Run bellai ingest first.")
    if (collection.metadata or {}).get("model") != model:
        raise ValueError("The embedding model changed. Run bellai ingest.")
    if not collection.count():
        raise ValueError("The index is empty. Run bellai ingest.")
    return collection


def _legacy_vectors(
    path: Path, model: str, chunks: list[Chunk]
) -> dict[str, list[float]]:
    """Reuse compatible vectors from the original default JSON index on first ingest."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["version"] != 1 or data["model"] != model:
            return {}
        ids = {chunk.id for chunk in chunks}
        return {
            row["chunk"]["id"]: row["vector"]
            for row in data["entries"]
            if row["chunk"]["id"] in ids
        }
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def build_index(
    path: Path,
    model: str,
    chunks: list[Chunk],
    embed: Embed,
    *,
    rebuild: bool = False,
    legacy_path: Path | None = None,
) -> bool:
    if not chunks:
        raise ValueError("No usable text was extracted. The index was not updated.")
    if path.is_file():
        raise ValueError("Pass a directory to --index for Chroma.")

    # L’empreinte couvre les métadonnées : corriger metadata.json publie une nouvelle collection,
    # sans appel d’embedding puisque les vecteurs sont repris par identifiant.
    fingerprint = hashlib.sha256("\n".join(
        json.dumps([chunk.id, chunk_metadata(chunk)], ensure_ascii=False, sort_keys=True) for chunk in chunks
    ).encode()).hexdigest()
    client = chromadb.PersistentClient(path=str(path.resolve()))
    active = _active_collection(path, client)
    metadata = {"model": model, "fingerprint": fingerprint}
    if (
        not rebuild and active is not None and active.metadata == metadata
        and active.count() == len(chunks)
    ):
        return False

    cached = {}
    if legacy_path is not None and not rebuild and active is None:
        cached = _legacy_vectors(legacy_path, model, chunks)
    reusable = None if rebuild or active is None or (active.metadata or {}).get("model") != model else active
    name = f"{COLLECTION_PREFIX}{uuid4().hex}"
    collection = client.create_collection(
        name,
        metadata=metadata,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )
    temporary = None
    try:
        for start in range(0, len(chunks), BATCH):
            batch = chunks[start:start + BATCH]
            if reusable is not None:
                cached.update(_stored_vectors(reusable, [chunk.id for chunk in batch if chunk.id not in cached]))
            missing = [chunk for chunk in batch if chunk.id not in cached]
            if missing:
                generated = embed([chunk.text for chunk in missing])
                _validate_vectors(generated, len(missing))
                cached.update((chunk.id, vector) for chunk, vector in zip(missing, generated, strict=True))
            vectors = [cached.pop(chunk.id) for chunk in batch]
            _validate_vectors(vectors, len(batch))
            collection.add(
                ids=[chunk.id for chunk in batch],
                embeddings=vectors,
                documents=[chunk.text for chunk in batch],
                metadatas=[chunk_metadata(chunk) for chunk in batch],
            )
        # Publish only complete collections. Previous readers can finish on their own collection.
        with NamedTemporaryFile(dir=path, mode="w", encoding="utf-8", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(name)
        os.replace(temporary, path / "active")
    except Exception:
        try:
            client.delete_collection(name)
        except ChromaError:
            pass
        raise
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    _purge(client, keep={name, *([active.name] if active is not None else [])})
    return True


def _stored_vectors(collection: Collection, ids: list[str]) -> dict[str, list[float]]:
    """Vecteurs déjà calculés dans la collection active, par identifiant de passage."""
    if not ids:
        return {}
    stored = collection.get(ids=ids, include=["embeddings"])
    return {id_: [float(x) for x in vector] for id_, vector in zip(stored["ids"], stored["embeddings"], strict=True)}


def _purge(client: ClientAPI, keep: set[str]) -> None:
    """Supprime les anciennes collections. Garde la nouvelle et la précédente, que des lecteurs
    en cours (serveur web) peuvent encore utiliser jusqu’à la fin de leur requête."""
    for collection in client.list_collections():
        name = collection if isinstance(collection, str) else collection.name
        if name.startswith(COLLECTION_PREFIX) and name not in keep:
            try:
                client.delete_collection(name)
            except ChromaError:
                pass


def query(collection: Collection, vector: list[float], k: int, where: dict | None = None) -> list[Match]:
    """Cherche les k passages les plus proches d’un vecteur, avec un filtre Chroma optionnel."""
    result = collection.query(
        query_embeddings=[vector], n_results=k, where=where,
        include=["documents", "metadatas", "distances"],
    )
    return [
        Match(_chunk(id_, metadata, document), 1.0 - distance)
        for id_, metadata, document, distance in zip(
            result["ids"][0], result["metadatas"][0], result["documents"][0], result["distances"][0],
            strict=True,
        )
    ]


def embed_question(question: str, embed: Embed) -> list[float]:
    return embed_questions([question], embed)[0]


def embed_questions(questions: list[str], embed: Embed) -> list[list[float]]:
    """Un seul appel d'embedding pour toutes les questions."""
    vectors = embed(questions)
    _validate_vectors(vectors, len(questions))
    return vectors


def retrieve(
    collection: Collection, question: str, k: int, embed: Embed, where: dict | None = None
) -> list[Match]:
    if k < 1 or not question.strip():
        raise ValueError("Provide a nonempty question and a positive top-k.")
    return query(collection, embed_question(question, embed), k, where)
