"""Extract local documents and preserve page provenance through chunking."""

import hashlib
import re
import subprocess
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

from .metadata import METADATA_FILE, DocumentMetadata, load_metadata, table_key

# Extensions accepted at ingestion, case-insensitive.
SUPPORTED = {".pdf", ".txt", ".md"}
# Finds article starts: "Art. 37/2.", "Art. 2bis", "Article premier", "Article unique",
# "Artikel 1". The num group captures the number.
SUFFIXES = r"bis|ter|quater|quinquies|sexies|septies|octies|novies|decies"
ARTICLE = re.compile(
    r"(?im)^[ \t]*(?:art(?:ikel|icle)?\.?)[ \t]+"
    rf"(?P<num>\d+(?:er|re)?(?:/\d+)*(?:[ \t]*-[ \t]*\d+(?:/\d+)*)?(?:[ \t]*(?:{SUFFIXES})\b)?|premier\b|unique\b)"
    # A heading is followed by a period, an end of line, a §, a bracket or a capital letter;
    # a cross-reference in the text ("article 37, § 1er", "article 5 de la loi") is not.
    r"(?=[ \t]*(?:[.:]|$)|[ \t]+(?-i:[§(\[<«A-ZÀ-Ý]))"
)
# Structural lines without content: chapter and section titles, table of contents entries.
STRUCTURAL = re.compile(
    r"(?i)^[\s.:–-]*(?:(?:titre|chapitre|section|sous-section|livre|partie|titel|hoofdstuk|"
    r"afdeling|onderafdeling|table des matières|inhoud\w*)\b.*|\(\s*\.\.\.\s*-\s*\.\.\.\s*\)|[ivxlc\d]+\.?)?\s*$"
)
# Preferred cuts, in order: before a "§ 2." paragraph, then blank line, sentence, line, space.
CUT_PATTERNS = tuple(
    re.compile(pattern) for pattern in (r"\n(?=[ \t]*§[ \t]*\d)", r"\n\s*\n", r"[.!?]\s+", r"\n", r"\s+")
)


@dataclass(frozen=True)
# Indexable text passage and the information needed to find its source.
# Field names match the Chroma metadata keys and metadata.json: they stay in French.
class Chunk:
    # Stable ID derived from the passage's location and text.
    id: str
    # File path relative to the corpus root.
    source: str
    # PDF page number starting at 1, or None for a text file.
    page: int | None
    # Content used for the embedding and sent to the model if the passage is selected.
    text: str
    # Legal metadata (metadata.json). Empty if the corpus has no table or the file is not in
    # it. Placed last with default values: code that builds Chunk(id, source, page, text)
    # keeps working.
    chunk_id: str | None = None          # readable ID, e.g. law_1978_art_37_2_v20260801_1
    source_id: str | None = None         # e.g. law_1978
    article: str | None = None           # e.g. 37/2
    version_date: str | None = None      # YYYY-MM-DD
    themes: tuple[str, ...] = ()
    niveau: str | None = None
    langue: str | None = None
    # Last PDF page of the passage when it runs onto the next page, else None.
    page_fin: int | None = None
    # Document title (metadata.json), used by the BM25 lexical search.
    titre: str | None = None


# Readable ID: article and version when the article is known, else page and position.
def readable_chunk_id(
    source_id: str, article: str | None, version_date: str | None, page: int | None, number: int
) -> str:
    if article:
        slug = re.sub(r"[^0-9a-z]+", "_", article.lower()).strip("_")
        version = f"_v{version_date.replace('-', '')}" if version_date else ""
        return f"{source_id}_art_{slug}{version}_{number}"
    return f"{source_id}_p{page}_{number}" if page is not None else f"{source_id}_{number}"


# Reads the document and returns a list of (page number, text) pairs.
def read_pages(path: Path) -> list[tuple[int | None, str]]:
    if path.suffix.lower() != ".pdf":
        # Reads the text file in one block. utf-8-sig accepts an optional BOM.
        return [(None, path.read_text(encoding="utf-8-sig"))]

    try:
        # Poppler writes UTF-8 text to stdout, keeping the line layout.
        result = subprocess.run(
            ["pdftotext", "-enc", "UTF-8", "-layout", str(path.resolve()), "-"],
            capture_output=True, check=True, timeout=120,
        )
    except FileNotFoundError:
        raise RuntimeError("PDF extraction requires pdftotext (Poppler).") from None
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"pdftotext exited with status {exc.returncode}") from None
    # Splits pages on form feeds and removes the final separator.
    pages = result.stdout.decode("utf-8").removesuffix("\f").split("\f")
    # Pairs texts with their PDF pages, keeping the position of empty pages.
    return list(enumerate(pages, 1))


def strip_repeated_edges(pages: list[tuple[int | None, str]]) -> list[tuple[int | None, str]]:
    """Removes repeated headers and footers ("page 24 / 61", "Copyright Moniteur belge").

    The first or last line of a page is removed if, with digits and spaces normalised, it
    comes back at a page edge on at least 3 pages and half of the pages.
    """
    def key(line: str) -> str:
        return re.sub(r"\s+", " ", re.sub(r"\d+", "#", line.strip()))

    def edges(text: str) -> list[str]:
        lines = [line for line in text.splitlines() if line.strip()]
        return lines[:1] + lines[-1:]

    filled = [text for _, text in pages if text.strip()]
    if len(filled) < 3:
        return pages
    counts = Counter(k for text in filled for k in {key(line) for line in edges(text)})
    repeated = {k for k, n in counts.items() if n >= max(3, 0.5 * len(filled))}
    cleaned = []
    for page, text in pages:
        lines = text.splitlines()
        filled_idx = [i for i, line in enumerate(lines) if line.strip()]
        drop = {i for i in filled_idx[:1] + filled_idx[-1:] if key(lines[i]) in repeated}
        cleaned.append((page, "\n".join(line for i, line in enumerate(lines) if i not in drop)))
    return cleaned


def _article_number(raw: str) -> str:
    number = re.sub(r"\s+", "", raw.lower())
    if number == "premier":
        return "1"
    return re.sub(r"^(\d+)(?:er|re)", r"\1", number)


def article_sections(text: str) -> list[tuple[int, int, str | None]]:
    """Splits the text into (start, end, article) sections. The section before the first article,
    and table of contents entries ("Art. 2-12", "Art. 5" followed by a title), have no article."""
    candidates = list(ARTICLE.finditer(text))
    heads: list[tuple[int, str]] = []
    for i, match in enumerate(candidates):
        number = _article_number(match["num"])
        end = candidates[i + 1].start() if i + 1 < len(candidates) else len(text)
        # Table of contents entry: a range ("Art. 2-12"), or a heading directly followed by a
        # structural title ("Art. 5" then "CHAPITRE III"), or nothing at all.
        first = next((line for line in text[match.end():end].splitlines() if line.strip(" \t.")), "")
        if "-" in number or STRUCTURAL.match(first.strip(" \t.")):
            continue
        heads.append((match.start(), number))
    sections = []
    starts = [0, *(start for start, _ in heads), len(text)]
    articles = [None, *(number for _, number in heads)]
    for (left, right), article in zip(pairwise(starts), articles):
        if text[left:right].strip():
            sections.append((left, right, article))
    return sections


def _windows(text: str, left: int, right: int, size: int, overlap: int) -> Iterator[tuple[int, int]]:
    """(start, end) windows of at most size characters in text[left:right], with natural cuts."""
    start = left
    while start < right:
        end = min(start + size, right)
        if end < right:
            # Looks for a cut in the second half and makes sure the window moves on despite the overlap.
            minimum = start + max(size // 2, overlap + 1)
            # Prefers a paragraph, then a sentence, a line or a space.
            for pattern in CUT_PATTERNS:
                cut_end = max((cut.end() for cut in pattern.finditer(text, minimum, end)), default=0)
                if cut_end:
                    end = cut_end
                    break
        yield start, end
        if end == right:
            break
        # Repeats the last characters of the previous window.
        start = end - overlap


def split_spans(text: str, size: int, overlap: int) -> Iterator[tuple[int, int, str | None, str]]:
    """(start, end, article, text) passages: never spanning two articles."""
    if not 0 <= overlap < size:
        raise ValueError("Chunk settings must satisfy 0 <= overlap < size.")
    for left, right, article in article_sections(text):
        # Skips whitespace at section edges so that positions point at text.
        left += len(text[left:right]) - len(text[left:right].lstrip())
        right -= len(text[left:right]) - len(text[left:right].rstrip())
        for start, end in _windows(text, left, right, size, overlap):
            if chunk := text[start:end].strip():
                yield start, end, article, chunk


# Produces passages of at most size characters.
# overlap sets how much windows overlap within a section.
def split_text(text: str, size: int, overlap: int) -> Iterator[str]:
    """Keeps short sections whole and favours natural cuts."""
    for _, _, _, chunk in split_spans(text, size, overlap):
        yield chunk


# Walks root recursively and applies size and overlap to each page or text file.
def load_chunks(root: Path, size: int, overlap: int) -> tuple[list[Chunk], list[str]]:
    if not root.is_dir():
        raise ValueError(f"Document directory does not exist: {root}")
    if not 0 <= overlap < size:
        raise ValueError("Chunk settings must satisfy 0 <= overlap < size.")
    table = load_metadata(root)
    # Collects usable passages and the issues for the ingestion report.
    chunks: list[Chunk] = []
    issues: list[str] = []
    if table is not None:
        present = {table_key(p.relative_to(root).as_posix()) for p in root.rglob("*") if p.is_file()}
        issues.extend(f"{name}: listed in {METADATA_FILE} but not found" for name in table if name not in present)
    # Sorts paths for a stable processing order.
    for path in sorted(root.rglob("*")):
        # Builds the path shown in citations and reports.
        source = path.relative_to(root).as_posix()
        # Skips symbolic links, which could point outside the corpus.
        if path.is_symlink():
            issues.append(f"{source}: skipped symbolic link")
            continue
        if not path.is_file() or source == METADATA_FILE:
            continue
        if path.suffix.lower() not in SUPPORTED:
            issues.append(f"{source}: unsupported format")
            continue
        try:
            pages = read_pages(path)
        except (OSError, UnicodeError, RuntimeError, subprocess.TimeoutExpired) as exc:
            issues.append(f"{source}: extraction failed ({exc})")
            continue
        meta: DocumentMetadata | None = None
        if table is not None:
            meta = table.get(table_key(source))
            if meta is None:
                issues.append(f"{source}: missing from {METADATA_FILE}")
        # Joins pages so that an article split by a page break stays in one piece.
        # offsets[i] is the start position of page numbers[i] in the full text.
        text, offsets, numbers = "", [], []
        for page, page_text in strip_repeated_edges(pages):
            if not page_text.strip():
                # Names the page in the issue when a number is available.
                location = f"{source}, p. {page}" if page is not None else source
                issues.append(f"{location}: no extractable text")
                continue
            offsets.append(len(text))
            numbers.append(page)
            text += page_text + "\n"
        per_key: Counter[str] = Counter()
        for number, (start, end, article, part) in enumerate(split_spans(text, size, overlap), 1):
            page = numbers[bisect_right(offsets, start) - 1]
            last = numbers[bisect_right(offsets, end - 1) - 1]
            page_fin = last if last != page else None
            # Combines path, position and text to tell passages apart.
            # The prefix of the SHA-256 digest is the ID stored with the passage.
            identity = f"{source}\0{number}\0{part}"
            chunk_id = hashlib.sha256(identity.encode()).hexdigest()[:24]
            if meta is None:
                chunks.append(Chunk(chunk_id, source, page, part, article=article, page_fin=page_fin))
                continue
            # Numbering per article (or per page outside articles).
            per_key[article if article else f"p{page}"] += 1
            chunks.append(Chunk(
                chunk_id, source, page, part,
                chunk_id=readable_chunk_id(
                    meta.source_id, article, meta.version_date, page, per_key[article if article else f"p{page}"]
                ),
                source_id=meta.source_id, article=article, version_date=meta.version_date,
                themes=meta.themes, niveau=meta.niveau, langue=meta.langue, page_fin=page_fin,
                titre=meta.titre,
            ))
    # Returns the extracted passages and the list of issues found.
    return chunks, issues
