"""Legal metadata of the corpus documents, read from a hand-written table.

The table's keys and values (titre, niveau, langue, ...) stay in French: they are stored in the
Chroma index and must match the intake's values."""

import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from pathlib import Path

# Name of the table, at the root of the corpus. It is excluded from ingestion.
METADATA_FILE = "metadata.json"

# Same values as RagContext.themes and RagContext.niveaux (checked by the tests).
THEMES = ("embauche", "licenciement", "chomage", "discrimination")
LEVELS = ("ue", "federal", "wallonie", "bruxelles", "flandre", "communaute_germanophone")
LANGUAGES = ("fr", "nl", "en", "de")
SOURCE_ID = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)*$")


def table_key(relative_path: str) -> str:
    """Table key: macOS returns accented names in NFD, the table is written in NFC."""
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
    source_id, title = entry.get("source_id"), entry.get("titre")
    level, themes, language = entry.get("niveau"), entry.get("themes"), entry.get("langue")
    version_date = entry.get("version_date")
    if not isinstance(source_id, str) or not SOURCE_ID.match(source_id):
        raise ValueError(f"{METADATA_FILE}: {name}: source_id must be lowercase snake_case.")
    if not isinstance(title, str) or not title.strip():
        raise ValueError(f"{METADATA_FILE}: {name}: titre is required.")
    if level not in LEVELS:
        raise ValueError(f"{METADATA_FILE}: {name}: niveau must be one of {', '.join(LEVELS)}.")
    if not isinstance(themes, list) or not themes or any(t not in THEMES for t in themes):
        raise ValueError(f"{METADATA_FILE}: {name}: themes must be a nonempty list of {', '.join(THEMES)}.")
    if language not in LANGUAGES:
        raise ValueError(f"{METADATA_FILE}: {name}: langue must be one of {', '.join(LANGUAGES)}.")
    if version_date is not None:
        try:
            date.fromisoformat(version_date)
        except (TypeError, ValueError):
            raise ValueError(f"{METADATA_FILE}: {name}: version_date must be YYYY-MM-DD or null.") from None
    return DocumentMetadata(source_id, title.strip(), level, tuple(dict.fromkeys(themes)), language, version_date)


def load_metadata(root: Path) -> dict[str, DocumentMetadata] | None:
    """Table relative path → metadata, or None if the corpus has no table.

    An invalid table raises ValueError: better to refuse ingestion than to index a wrong filter.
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
