import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from bellai.agents.intake_agent.rag_context import build_rag_context
from bellai.agents.intake_agent.schema import CaseFile
from bellai.agents.legal_research_agent import research
from bellai.agents.legal_research_agent.documents import Chunk
from bellai.agents.legal_research_agent.filtering import (
    NO_FILTER, WITHOUT_THEMES, STRICT, build_where, filtered_query,
)
from bellai.agents.legal_research_agent.index import build_index, load_index, retrieve

QUESTION = [1.0, 0.0]


def chunk(id_: str, niveau: str | None, themes: tuple[str, ...], langue: str = "fr") -> Chunk:
    return Chunk(id_, f"{id_}.pdf", 1, f"Texte {id_}", niveau=niveau, themes=themes, langue=langue)


# The Flemish passage is the closest to the question: only the filter can exclude it.
CORPUS = {
    chunk("vdab", "flandre", ("chomage",), "nl"): [1.0, 0.0],
    chunk("forem", "wallonie", ("chomage",)): [0.9, 0.1],
    chunk("onem", "federal", ("chomage",)): [0.8, 0.2],
    chunk("loi_1978", "federal", ("licenciement", "embauche")): [0.95, 0.05],
    chunk("decret_bxl", "bruxelles", ("discrimination",)): [0.7, 0.3],
}


class FilteringTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        vectors = {c.text: v for c, v in CORPUS.items()}
        build_index(Path(self.directory.name), "model", list(CORPUS),
                    lambda texts: [vectors[t] for t in texts])
        self.collection = load_index(Path(self.directory.name), "model")

    def ids(self, matches):
        return [m.chunk.id for m in matches]

    def test_walloon_unemployment_question_returns_no_flemish_chunk(self):
        context = build_rag_context(CaseFile(cas_usage=["chomage"], region_domicile="wallonie"))
        matches, filter_stage = filtered_query(self.collection, QUESTION, 2, context["niveaux"], context["themes"])
        self.assertEqual(self.ids(matches), ["forem", "onem"])
        self.assertEqual(filter_stage, STRICT)
        self.assertNotIn("flandre", {m.chunk.niveau for m in matches})

    def test_fallback_completes_with_wider_filters_keeping_strict_matches_first(self):
        context = build_rag_context(CaseFile(cas_usage=["chomage"], region_domicile="wallonie"))
        # 2 Walloon or federal "unemployment" passages: first fill up without the themes.
        matches, filter_stage = filtered_query(self.collection, QUESTION, 3, context["niveaux"], context["themes"])
        self.assertEqual(self.ids(matches), ["forem", "onem", "loi_1978"])
        self.assertEqual(filter_stage, WITHOUT_THEMES)
        # More passages than the levels provide: finish without a filter.
        matches, filter_stage = filtered_query(self.collection, QUESTION, 5, context["niveaux"], context["themes"])
        self.assertEqual(self.ids(matches), ["forem", "onem", "loi_1978", "vdab", "decret_bxl"])
        self.assertEqual(filter_stage, NO_FILTER)

    def test_without_filter_behaviour_is_unchanged(self):
        unfiltered = retrieve(self.collection, "q", 3, Mock(return_value=[QUESTION]))
        matches, filter_stage = filtered_query(self.collection, QUESTION, 3, [], [])
        self.assertEqual(matches, unfiltered)
        self.assertEqual(self.ids(matches), ["vdab", "loi_1978", "forem"])
        self.assertEqual(filter_stage, NO_FILTER)

    def test_where_always_adds_eu_and_federal_and_ignores_empty_lists(self):
        self.assertIsNone(build_where([], []))
        self.assertEqual(build_where(["wallonie"], []), {"niveau": {"$in": ["ue", "federal", "wallonie"]}})
        self.assertEqual(build_where([], ["chomage"]), {"themes": {"$contains": "chomage"}})
        self.assertEqual(
            build_where(["federal"], ["chomage", "embauche"]),
            {"$and": [
                {"niveau": {"$in": ["ue", "federal"]}},
                {"$or": [{"themes": {"$contains": "chomage"}}, {"themes": {"$contains": "embauche"}}]},
            ]},
        )

    def test_language_does_not_filter_the_applicable_law(self):
        # A French speaker working in Flanders must get the Flemish text (in Dutch).
        context = build_rag_context(
            CaseFile(langue="fr", cas_usage=["chomage"], region_domicile="flandre")
        )
        matches, _ = filtered_query(self.collection, QUESTION, 1, context["niveaux"], context["themes"])
        self.assertEqual(self.ids(matches), ["vdab"])

    def test_research_uses_the_intake_context_and_reports_the_filter(self):
        context = build_rag_context(CaseFile(
            cas_usage=["chomage"], region_domicile="wallonie", questions_juridiques=["Allocations ?"],
        ))
        embed = Mock(return_value=[QUESTION])
        chat = Mock(return_value='{"found": true, "answer": "Voir [S1]."}')
        [finding] = research(context, embedding_model="model", embed=embed, chat=chat,
                             index=Path(self.directory.name), top_k=2)
        embed.assert_called_once_with(["Allocations ?"])
        self.assertEqual([c.id for c in finding.sources.values()], ["forem"])
        self.assertEqual(finding.filter_stage, STRICT)
        payload = chat.call_args.args[1]
        self.assertIn("Texte forem", payload)
        self.assertIn("Texte onem", payload)
        self.assertNotIn("Texte vdab", payload)


if __name__ == "__main__":
    unittest.main()
