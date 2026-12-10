"""Métadonnées juridiques des documents du corpus, lues dans une table écrite à la main."""

import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from pathlib import Path

# Nom de la table, à la racine du corpus. Elle est exclue de l'ingestion.
METADATA_FILE = "metadata.json"

# Mêmes valeurs que ContexteRAG.themes et ContexteRAG.niveaux (vérifié par les tests).
THEMES = ("embauche", "licenciement", "chomage", "discrimination")
NIVEAUX = ("ue", "federal", "wallonie", "bruxelles", "flandre", "communaute_germanophone")
LANGUES = ("fr", "nl", "en", "de")
SOURCE_ID = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)*$")


def table_key(relative_path: str) -> str:
    """Clé de la table : macOS renvoie les noms accentués en NFD, la table est écrite en NFC."""
    return unicodedata.normalize("NFC", relative_path)


@dataclass(frozen=True)
class DocumentMetadata:
    source_id: str
    titre: str
    niveau: str
    themes: tuple[str, ...]
    langue: str
    version_date: str | None


def _document(name: str, entry: object) -> DocumentMetadata:
    if not isinstance(entry, dict):
        raise ValueError(f"{METADATA_FILE}: {name}: expected an object.")
    source_id, titre = entry.get("source_id"), entry.get("titre")
    niveau, themes, langue = entry.get("niveau"), entry.get("themes"), entry.get("langue")
    version_date = entry.get("version_date")
    if not isinstance(source_id, str) or not SOURCE_ID.match(source_id):
        raise ValueError(f"{METADATA_FILE}: {name}: source_id must be lowercase snake_case.")
    if not isinstance(titre, str) or not titre.strip():
        raise ValueError(f"{METADATA_FILE}: {name}: titre is required.")
    if niveau not in NIVEAUX:
        raise ValueError(f"{METADATA_FILE}: {name}: niveau must be one of {', '.join(NIVEAUX)}.")
    if not isinstance(themes, list) or not themes or any(t not in THEMES for t in themes):
        raise ValueError(f"{METADATA_FILE}: {name}: themes must be a nonempty list of {', '.join(THEMES)}.")
    if langue not in LANGUES:
        raise ValueError(f"{METADATA_FILE}: {name}: langue must be one of {', '.join(LANGUES)}.")
    if version_date is not None:
        try:
            date.fromisoformat(version_date)
        except (TypeError, ValueError):
            raise ValueError(f"{METADATA_FILE}: {name}: version_date must be YYYY-MM-DD or null.") from None
    return DocumentMetadata(source_id, titre.strip(), niveau, tuple(dict.fromkeys(themes)), langue, version_date)


def load_metadata(root: Path) -> dict[str, DocumentMetadata] | None:
    """Table chemin relatif → métadonnées, ou None si le corpus n'a pas de table.

    Une table invalide lève ValueError : mieux vaut refuser l'ingestion qu'indexer un filtre faux.
    """
    path = root / METADATA_FILE
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{METADATA_FILE}: unreadable ({exc}).") from None
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("documents"), dict):
        raise ValueError(f"{METADATA_FILE}: expected {{\"version\": 1, \"documents\": {{...}}}}.")
    table = {table_key(name): _document(name, entry) for name, entry in data["documents"].items()}
    seen: dict[str, str] = {}
    for name, meta in table.items():
        if meta.source_id in seen:
            raise ValueError(f"{METADATA_FILE}: source_id {meta.source_id!r} used by {seen[meta.source_id]} and {name}.")
        seen[meta.source_id] = name
    return table
