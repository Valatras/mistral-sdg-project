import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from bellai.agents.intake_agent.rag_context import construire_contexte_rag
from bellai.agents.intake_agent.schema import CaseFile
from bellai.agents.legal_research_agent import research
from bellai.agents.legal_research_agent.documents import Chunk, load_chunks
from bellai.agents.legal_research_agent.filtering import build_where, filtered_query
from bellai.agents.legal_research_agent.hybrid import (
    LexicalIndex, bm25_text, hybrid_query, lexical_index, matches_where, rrf, tokenize,
)
from bellai.agents.legal_research_agent.index import Match, build_index, chunk_metadata, load_index

CORPUS_DIR = Path(__file__).resolve().parents[1] / "fichier_rag"
LOI = "Loi du 3 juillet 1978 relative aux contrats de travail"
CCT = "CCT n° 109 du 12 février 2014 concernant la motivation du licenciement"


def chunk(id_, text, source_id=None, article=None, titre=None, niveau="federal", themes=("licenciement",)):
    return Chunk(id_, f"{source_id or id_}.pdf", 1, text, source_id=source_id, article=article,
                 titre=titre, niveau=niveau, themes=themes)


# Vecteurs choisis pour que la recherche vectorielle seule se trompe : le passage qui CITE
# l'article 37/2 (art. 37/3) est le plus proche de la question.
CORPUS = {
    chunk("art_37_3", "Il ne peut être dérogé aux délais de préavis prévus à l'article 37/2. "
          "Les délais de l'article 37/2 sont impératifs.", "law_1978", "37/3", LOI): [1.0, 0.0],
    chunk("art_37_2_a", "Art. 37/2. § 1er. Lorsque le congé est donné par l'employeur, le délai "
          "de préavis est fixé selon l'ancienneté.", "law_1978", "37/2", LOI): [0.97, 0.03],
    chunk("art_37_2_b", "§ 2. Lorsque le congé est donné par le travailleur, le délai de préavis est réduit de moitié "
          "et ne peut dépasser treize semaines, quelle que soit l'ancienneté acquise.",
          "law_1978", "37/2", LOI): [0.6, 0.4],
    chunk("loi_2013", "Dans la même loi, il est inséré un article 37/2 rédigé comme suit.",
          "law_2013_statut_unique", "3", "Loi du 26 décembre 2013 statut unique"): [0.9, 0.1],
    chunk("cct_art_3", "Le travailleur licencié a le droit de connaître les motifs concrets "
          "qui ont conduit à son licenciement.", "cct_109", "3", CCT): [0.2, 0.8],
    chunk("doctrine", "Le tribunal rappelle que l'employeur doit répondre à la demande de motifs "
          "dans les deux mois, comme le prévoit la CCT n° 109, faute de quoi une amende civile "
          "de deux semaines de rémunération est due au travailleur licencié.",
          "jtt_2024", None, "Journal des tribunaux du travail"): [0.1, 0.9],
    chunk("vdab", "Artikel 37/2 van het decreet: de werkzoekende schrijft zich in bij de VDAB en volgt "
          "het traject dat hem wordt aangeboden binnen een termijn van dertig dagen.",
          "decreet_vl", "37/2", "Vlaams decreet", niveau="flandre", themes=("chomage",)): [0.3, 0.7],
    **{chunk(f"filler_{i}", f"Disposition diverse numéro {i} sur les vacances annuelles et le "
             f"bien-être au travail.", "law_misc", str(100 + i), "Loi diverse"): [0.5, 0.5]
       for i in range(8)},
}


class HybridUnitTests(unittest.TestCase):
    def test_tokenize_keeps_article_numbers_and_drops_accents(self):
        self.assertEqual(tokenize("Art. 37/2, § 1er — délai ÉCHU, CCT n° 109"),
                         ["art", "37/2", "1", "er", "delai", "echu", "cct", "n", "109"])

    def test_bm25_text_puts_metadata_before_the_passage(self):
        text = bm25_text(CORPUS_KEYS["art_37_2_b"])
        self.assertTrue(text.startswith(f"law 1978 {LOI} article 37/2 article 37/2 article 37/2 § 2."))

    def test_rrf_rewards_passages_found_by_both_lists(self):
        a, b, c = (chunk(i, i) for i in "abc")
        fused = rrf([[Match(a, 0.9), Match(b, 0.8)], [Match(b, 12.0), Match(c, 3.0)]])
        self.assertEqual([m.chunk.id for m in fused], ["b", "a", "c"])
        self.assertAlmostEqual(fused[0].score, 1 / 62 + 1 / 61)

    def test_python_filter_matches_chroma_filter(self):
        with tempfile.TemporaryDirectory() as directory:
            collection = indexed(directory)
            metadata = {c.id: chunk_metadata(c) for c in CORPUS}
            for niveaux, themes in [(["wallonie"], ["chomage"]), (["flandre"], ["chomage", "licenciement"]),
                                    ([], ["licenciement"]), (["bruxelles"], [])]:
                where = build_where(niveaux, themes)
                expected = set(collection.get(where=where)["ids"])
                self.assertEqual({i for i, m in metadata.items() if matches_where(m, where)}, expected)


CORPUS_KEYS = {c.id: c for c in CORPUS}


def indexed(directory):
    vectors = {c.text: v for c, v in CORPUS.items()}
    build_index(Path(directory), "model", list(CORPUS), lambda texts: [vectors[t] for t in texts])
    return load_index(Path(directory), "model")


class HybridSearchTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.collection = indexed(self.directory.name)

    def ids(self, matches):
        return [m.chunk.id for m in matches]

    def test_article_37_2_returns_the_article_first_although_dense_search_prefers_a_citation(self):
        dense_first = self.collection.query(query_embeddings=[[1.0, 0.0]], n_results=1)["ids"][0]
        self.assertEqual(dense_first, ["art_37_3"])
        # Chemin réel de research() : dossier de licenciement en Wallonie (le décret flamand,
        # qui a aussi un « Artikel 37/2 », est écarté par le filtre de l'étape 2).
        context = construire_contexte_rag(CaseFile(cas_usage=["licenciement"], region_travail="wallonie"))
        matches, _ = filtered_query(self.collection, [1.0, 0.0], 3, context["niveaux"],
                                    context["themes"], question="article 37/2")
        self.assertEqual(matches[0].chunk.id, "art_37_2_a")
        self.assertEqual((matches[0].chunk.source_id, matches[0].chunk.article), ("law_1978", "37/2"))

    def test_cct_109_returns_the_agreement_before_the_commentary(self):
        matches = hybrid_query(self.collection, "CCT n° 109", [0.15, 0.85], 3)
        self.assertEqual(matches[0].chunk.source_id, "cct_109")

    def test_filters_apply_to_both_lists(self):
        context = construire_contexte_rag(CaseFile(cas_usage=["licenciement"], region_travail="wallonie"))
        matches, filtre = filtered_query(self.collection, [1.0, 0.0], 3, context["niveaux"],
                                         context["themes"], question="article 37/2")
        self.assertEqual(filtre, "strict")
        self.assertNotIn("vdab", self.ids(matches))
        # Sans filtre, BM25 trouve bien le décret flamand (« Artikel 37/2 »).
        self.assertIn("vdab", self.ids(lexical_index(self.collection).search("article 37/2", 10)))

    def test_lexical_index_is_cached_per_published_collection(self):
        first = lexical_index(self.collection)
        self.assertIs(lexical_index(load_index(Path(self.directory.name), "model")), first)
        extra = chunk("nouveau", "Texte ajouté.", "law_misc", "999", "Loi diverse")
        vectors = {c.text: v for c, v in CORPUS.items()} | {"Texte ajouté.": [0.5, 0.5]}
        build_index(Path(self.directory.name), "model", [*CORPUS, extra], lambda t: [vectors[x] for x in t])
        rebuilt = lexical_index(load_index(Path(self.directory.name), "model"))
        self.assertIsNot(rebuilt, first)
        self.assertIn("nouveau", [c.id for c in rebuilt.chunks])

    def test_research_uses_hybrid_search_with_one_embedding_call(self):
        context = construire_contexte_rag(CaseFile(
            cas_usage=["licenciement"], region_travail="wallonie", questions_juridiques=["article 37/2"],
        ))
        embed = Mock(return_value=[[1.0, 0.0]])
        chat = Mock(return_value='{"found": true, "answer": "Voir [S1]."}')
        [finding] = research(context, embedding_model="model", embed=embed, chat=chat,
                             index=Path(self.directory.name), top_k=3)
        embed.assert_called_once_with(["article 37/2"])
        self.assertEqual(finding.sources["S1"].id, "art_37_2_a")

    def test_empty_or_unknown_question_words_fall_back_to_dense_results(self):
        self.assertEqual(lexical_index(self.collection).search("?!", 3), [])
        self.assertEqual(self.ids(hybrid_query(self.collection, "?!", [1.0, 0.0], 2)), ["art_37_3", "art_37_2_a"])


@unittest.skipUnless(shutil.which("pdftotext"), "pdftotext is not installed")
class RealCorpusLexicalTests(unittest.TestCase):
    """Côté BM25 sur le vrai corpus (sans API) : la référence exacte sort en tête."""

    @classmethod
    def setUpClass(cls):
        chunks, _ = load_chunks(CORPUS_DIR, 1200, 150)
        cls.index = LexicalIndex([c.id for c in chunks], [chunk_metadata(c) for c in chunks],
                                 [c.text for c in chunks])

    def test_article_37_2_of_the_1978_law_comes_first(self):
        [first] = self.index.search("article 37/2", 1)
        self.assertEqual((first.chunk.source_id, first.chunk.article), ("law_1978", "37/2"))

    def test_cct_109_comes_first(self):
        [first] = self.index.search("CCT n° 109", 1)
        self.assertEqual(first.chunk.source_id, "cct_109")


if __name__ == "__main__":
    unittest.main()
