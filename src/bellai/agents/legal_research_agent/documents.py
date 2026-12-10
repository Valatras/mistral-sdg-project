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

# Extensions reconnues à l’ingestion, indépendamment de la casse.
SUPPORTED = {".pdf", ".txt", ".md"}
# Repère les débuts d’articles : « Art. 37/2. », « Art. 2bis », « Article premier »,
# « Article unique », « Artikel 1 ». Le groupe num capte le numéro.
SUFFIXES = r"bis|ter|quater|quinquies|sexies|septies|octies|novies|decies"
ARTICLE = re.compile(
    r"(?im)^[ \t]*(?:art(?:ikel|icle)?\.?)[ \t]+"
    rf"(?P<num>\d+(?:er|re)?(?:/\d+)*(?:[ \t]*-[ \t]*\d+(?:/\d+)*)?(?:[ \t]*(?:{SUFFIXES})\b)?|premier\b|unique\b)"
    # Un en-tête est suivi d’un point, d’une fin de ligne, d’un §, d’une parenthèse ou d’une
    # majuscule ; un renvoi dans le texte (« article 37, § 1er », « article 5 de la loi ») ne l’est pas.
    r"(?=[ \t]*(?:[.:]|$)|[ \t]+(?-i:[§(\[<«A-ZÀ-Ý]))"
)
# Lignes de structure sans contenu : titres de chapitre, de section, entrées de table des matières.
STRUCTURAL = re.compile(
    r"(?i)^[\s.:–-]*(?:(?:titre|chapitre|section|sous-section|livre|partie|titel|hoofdstuk|"
    r"afdeling|onderafdeling|table des matières|inhoud\w*)\b.*|\(\s*\.\.\.\s*-\s*\.\.\.\s*\)|[ivxlc\d]+\.?)?\s*$"
)
# Coupures préférées, dans l’ordre : avant un paragraphe « § 2. », puis ligne vide, phrase, ligne, espace.
CUT_PATTERNS = tuple(
    re.compile(pattern) for pattern in (r"\n(?=[ \t]*§[ \t]*\d)", r"\n\s*\n", r"[.!?]\s+", r"\n", r"\s+")
)


@dataclass(frozen=True)
# Passage de texte indexable et informations permettant de retrouver sa source.
class Chunk:
    # Identifiant stable dérivé de l’emplacement et du texte du passage.
    id: str
    # Chemin du fichier relatif à la racine du corpus.
    source: str
    # Numéro de page PDF à partir de 1, ou None pour un fichier texte.
    page: int | None
    # Contenu utilisé pour l’embedding et transmis au modèle si le passage est retenu.
    text: str
    # Métadonnées juridiques (metadata.json). Vides si le corpus n’a pas de table ou si le
    # fichier n’y figure pas. Placées en dernier avec des valeurs par défaut : le code qui
    # construit Chunk(id, source, page, text) reste valable.
    chunk_id: str | None = None          # identifiant lisible, ex. law_1978_art_37_2_v20260801_1
    source_id: str | None = None         # ex. law_1978
    article: str | None = None           # ex. 37/2
    version_date: str | None = None      # AAAA-MM-JJ
    themes: tuple[str, ...] = ()
    niveau: str | None = None
    langue: str | None = None
    # Dernière page PDF du passage quand il déborde sur la page suivante, sinon None.
    page_fin: int | None = None
    # Titre du document (metadata.json), utilisé par la recherche lexicale BM25.
    titre: str | None = None


# Identifiant lisible : article et version quand l’article est connu, sinon page et position.
def readable_chunk_id(
    source_id: str, article: str | None, version_date: str | None, page: int | None, number: int
) -> str:
    if article:
        slug = re.sub(r"[^0-9a-z]+", "_", article.lower()).strip("_")
        version = f"_v{version_date.replace('-', '')}" if version_date else ""
        return f"{source_id}_art_{slug}{version}_{number}"
    return f"{source_id}_p{page}_{number}" if page is not None else f"{source_id}_{number}"


# Lit le document et renvoie une liste de couples (numéro de page, texte).
def read_pages(path: Path) -> list[tuple[int | None, str]]:
    if path.suffix.lower() != ".pdf":
        # Lit le fichier texte d’un seul bloc. utf-8-sig accepte un éventuel BOM.
        return [(None, path.read_text(encoding="utf-8-sig"))]

    try:
        # Poppler extrait le texte UTF-8 sur stdout en conservant la disposition des lignes.
        result = subprocess.run(
            ["pdftotext", "-enc", "UTF-8", "-layout", str(path.resolve()), "-"],
            capture_output=True, check=True, timeout=120,
        )
    except FileNotFoundError:
        raise RuntimeError("PDF extraction requires pdftotext (Poppler).") from None
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"pdftotext exited with status {exc.returncode}") from None
    # Sépare les pages sur les sauts de page et retire le séparateur final.
    pages = result.stdout.decode("utf-8").removesuffix("\f").split("\f")
    # Associe les textes à leurs pages PDF en conservant la position des pages vides.
    return list(enumerate(pages, 1))


def strip_repeated_edges(pages: list[tuple[int | None, str]]) -> list[tuple[int | None, str]]:
    """Retire les en-têtes et pieds de page répétés (« page 24 / 61 », « Copyright Moniteur belge »).

    La première ou la dernière ligne d’une page est retirée si, chiffres et espaces normalisés,
    elle revient en bord de page sur au moins 3 pages et la moitié des pages.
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
    """Découpe le texte en sections (début, fin, article). La section avant le premier article,
    et les entrées de table des matières (« Art. 2-12 », « Art. 5 » suivi d’un titre), n’ont pas
    d’article."""
    candidates = list(ARTICLE.finditer(text))
    heads: list[tuple[int, str]] = []
    for i, match in enumerate(candidates):
        number = _article_number(match["num"])
        end = candidates[i + 1].start() if i + 1 < len(candidates) else len(text)
        # Entrée de table des matières : une plage (« Art. 2-12 »), ou un en-tête suivi directement
        # d’un titre de structure (« Art. 5 » puis « CHAPITRE III »), ou rien du tout.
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
    """Fenêtres (début, fin) d’au plus size caractères dans text[left:right], coupures naturelles."""
    start = left
    while start < right:
        end = min(start + size, right)
        if end < right:
            # Cherche une coupure dans la seconde moitié et garantit que la fenêtre avance malgré le recouvrement.
            minimum = start + max(size // 2, overlap + 1)
            # Préfère un paragraphe, puis une phrase, une ligne ou un espace.
            for pattern in CUT_PATTERNS:
                cut_end = max((cut.end() for cut in pattern.finditer(text, minimum, end)), default=0)
                if cut_end:
                    end = cut_end
                    break
        yield start, end
        if end == right:
            break
        # Reprend les derniers caractères de la fenêtre précédente.
        start = end - overlap


def split_spans(text: str, size: int, overlap: int) -> Iterator[tuple[int, int, str | None, str]]:
    """Passages (début, fin, article, texte) : jamais à cheval sur deux articles."""
    if not 0 <= overlap < size:
        raise ValueError("Chunk settings must satisfy 0 <= overlap < size.")
    for left, right, article in article_sections(text):
        # Ignore les blancs en bord de section pour que les positions désignent du texte.
        left += len(text[left:right]) - len(text[left:right].lstrip())
        right -= len(text[left:right]) - len(text[left:right].rstrip())
        for start, end in _windows(text, left, right, size, overlap):
            if chunk := text[start:end].strip():
                yield start, end, article, chunk


# Produit des passages d’au plus size caractères.
# overlap fixe le recouvrement des fenêtres au sein d’une même section.
def split_text(text: str, size: int, overlap: int) -> Iterator[str]:
    """Préserve les sections courtes et privilégie les coupures naturelles."""
    for _, _, _, chunk in split_spans(text, size, overlap):
        yield chunk


# Parcourt root récursivement et applique size et overlap à chaque page ou fichier texte.
def load_chunks(root: Path, size: int, overlap: int) -> tuple[list[Chunk], list[str]]:
    if not root.is_dir():
        raise ValueError(f"Document directory does not exist: {root}")
    if not 0 <= overlap < size:
        raise ValueError("Chunk settings must satisfy 0 <= overlap < size.")
    table = load_metadata(root)
    # Accumule les passages exploitables et les problèmes destinés au rapport d’ingestion.
    chunks: list[Chunk] = []
    issues: list[str] = []
    if table is not None:
        present = {table_key(p.relative_to(root).as_posix()) for p in root.rglob("*") if p.is_file()}
        issues.extend(f"{name}: listed in {METADATA_FILE} but not found" for name in table if name not in present)
    # Trie les chemins pour garantir un ordre de traitement stable.
    for path in sorted(root.rglob("*")):
        # Construit le chemin affiché dans les citations et les rapports.
        source = path.relative_to(root).as_posix()
        # Écarte les liens symboliques, qui pourraient pointer hors du corpus.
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
        # Concatène les pages pour qu’un article coupé par un saut de page reste d’un seul tenant.
        # offsets[i] est la position de début de la page numbers[i] dans le texte complet.
        text, offsets, numbers = "", [], []
        for page, page_text in strip_repeated_edges(pages):
            if not page_text.strip():
                # Précise la page dans le signalement lorsqu’un numéro est disponible.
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
            # Combine chemin, position et texte pour distinguer les passages.
            # Le préfixe de l’empreinte SHA-256 forme l’identifiant stocké avec le passage.
            identity = f"{source}\0{number}\0{part}"
            chunk_id = hashlib.sha256(identity.encode()).hexdigest()[:24]
            if meta is None:
                chunks.append(Chunk(chunk_id, source, page, part, article=article, page_fin=page_fin))
                continue
            # Numérotation propre à chaque article (ou à chaque page hors article).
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
    # Renvoie les passages extraits et la liste des problèmes rencontrés.
    return chunks, issues
