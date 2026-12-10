import json
import tempfile
import typing
import unittest
from pathlib import Path
from unittest.mock import Mock

import chromadb

from bellai.agents.intake_agent.rag_context import REGIONS
from bellai.agents.intake_agent.schema import CasUsage
from bellai.agents.legal_research_agent.documents import Chunk, load_chunks, readable_chunk_id
from bellai.agents.legal_research_agent.index import build_index, load_index, retrieve
from bellai.agents.legal_research_agent.metadata import (
    METADATA_FILE, NIVEAUX, THEMES, load_metadata, table_key,
)

CORPUS = Path(__file__).resolve().parents[1] / "fichier_rag"
ENTRY = {
    "source_id": "law_1978", "titre": "Loi du 3 juillet 1978", "niveau": "federal",
    "themes": ["licenciement", "embauche"], "langue": "fr", "version_date": "2026-08-01",
}


def write_table(root: Path, documents: dict) -> None:
    (root / METADATA_FILE).write_text(json.dumps({"version": 1, "documents": documents}), encoding="utf-8")


class MetadataTests(unittest.TestCase):
    def test_values_match_intake_context(self):
        self.assertEqual(set(THEMES), set(typing.get_args(CasUsage)) - {"autre"})
        self.assertEqual(NIVEAUX, ("ue", "federal", *REGIONS))

    def test_corpus_table_is_valid_and_covers_every_file(self):
        table = load_metadata(CORPUS)
        files = {table_key(p.name) for p in CORPUS.iterdir() if p.is_file() and p.name != METADATA_FILE}
        self.assertEqual(set(table), files)

    def test_chunks_carry_document_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "loi.txt").write_text("Texte de la loi.", encoding="utf-8")
            (root / "autre.txt").write_text("Sans métadonnées.", encoding="utf-8")
            write_table(root, {"loi.txt": ENTRY, "absent.pdf": {**ENTRY, "source_id": "absent"}})
            chunks, issues = load_chunks(root, 100, 10)
        loi = next(c for c in chunks if c.source == "loi.txt")
        self.assertEqual(
            (loi.source_id, loi.niveau, loi.themes, loi.langue, loi.version_date, loi.chunk_id),
            ("law_1978", "federal", ("licenciement", "embauche"), "fr", "2026-08-01", "law_1978_1"),
        )
        self.assertIsNone(next(c for c in chunks if c.source == "autre.txt").source_id)
        self.assertIn(f"autre.txt: missing from {METADATA_FILE}", issues)
        self.assertIn(f"absent.pdf: listed in {METADATA_FILE} but not found", issues)
        self.assertNotIn(METADATA_FILE, {c.source for c in chunks})

    def test_invalid_table_refuses_ingestion(self):
        bad = [
            {**ENTRY, "niveau": "europe"},
            {**ENTRY, "themes": []},
            {**ENTRY, "themes": ["autre"]},
            {**ENTRY, "version_date": "01/08/2026"},
            {**ENTRY, "source_id": "Loi 1978"},
        ]
        for entry in bad:
            with self.subTest(entry=entry), tempfile.TemporaryDirectory() as directory:
                write_table(Path(directory), {"loi.txt": entry})
                with self.assertRaises(ValueError):
                    load_metadata(Path(directory))
        with tempfile.TemporaryDirectory() as directory:
            write_table(Path(directory), {"a.txt": ENTRY, "b.txt": ENTRY})
            with self.assertRaisesRegex(ValueError, "used by"):
                load_metadata(Path(directory))

    def test_readable_chunk_id(self):
        self.assertEqual(readable_chunk_id("law_1978", "37/2", "2026-08-01", 24, 1), "law_1978_art_37_2_v20260801_1")
        self.assertEqual(readable_chunk_id("law_1978", "37/2", None, 24, 2), "law_1978_art_37_2_2")
        self.assertEqual(readable_chunk_id("onem_t199", None, "2026-05-04", 1, 2), "onem_t199_p1_2")
        self.assertEqual(readable_chunk_id("note", None, None, None, 3), "note_3")


class IndexReuseTests(unittest.TestCase):
    def chunk(self, id_: str, niveau: str = "federal") -> Chunk:
        return Chunk(id_, "loi.pdf", 1, f"Texte {id_}", chunk_id=f"law_1978_p1_{id_}", source_id="law_1978",
                     version_date="2026-08-01", themes=("licenciement",), niveau=niveau, langue="fr")

    def test_metadata_round_trips_through_chroma(self):
        with tempfile.TemporaryDirectory() as directory:
            a = self.chunk("1")
            build_index(Path(directory), "model", [a], Mock(return_value=[[1, 0]]))
            [match] = retrieve(load_index(Path(directory), "model"), "q", 1, Mock(return_value=[[1, 0]]))
        self.assertEqual(match.chunk, a)

    def test_reingest_reuses_vectors_and_purges_old_collections(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            embed = Mock(side_effect=lambda texts: [[1.0, float(i + 1)] for i in range(len(texts))])
            self.assertTrue(build_index(path, "model", [self.chunk("1"), self.chunk("2")], embed))
            embed.reset_mock()

            # Sans changement : rien n'est publié, aucun appel d'embedding.
            self.assertFalse(build_index(path, "model", [self.chunk("1"), self.chunk("2")], embed))
            # Métadonnée corrigée : nouvelle collection, vecteurs repris.
            self.assertTrue(build_index(path, "model", [self.chunk("1", "wallonie"), self.chunk("2")], embed))
            # Un passage ajouté : seul lui est embeddé.
            self.assertTrue(build_index(path, "model", [self.chunk("1", "wallonie"), self.chunk("2"), self.chunk("3")], embed))
            embed.assert_called_once_with(["Texte 3"])

            collection = load_index(path, "model")
            self.assertEqual(collection.get(ids=["1"])["metadatas"][0]["niveau"], "wallonie")
            names = [c.name for c in chromadb.PersistentClient(path=str(path)).list_collections()]
            self.assertEqual(len(names), 2)  # la collection active et la précédente
            self.assertIn(collection.name, names)


if __name__ == "__main__":
    unittest.main()
