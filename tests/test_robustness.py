import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import date
from pathlib import Path
from unittest.mock import Mock, patch

from bellai.agents.intake_agent.schema import CaseFile
from bellai.agents.legal_research_agent import research, research_with_mistral
from bellai.agents.legal_research_agent.answer import InvalidAnswer, generate_answer
from bellai.agents.legal_research_agent.documents import Chunk
from bellai.agents.legal_research_agent.index import Match, build_index
from bellai.config import RETRY, Models, api_error, masquer
from bellai.evals import intake as evaluation

KEY = "sk-test-0123456789abcdef"


class ApiErrorTests(unittest.TestCase):
    def test_masks_known_keys_and_secret_patterns(self):
        message = masquer(f"bad key {KEY}, Authorization: Bearer abc.def, api_key=zzz", KEY)
        self.assertNotIn(KEY, message)
        self.assertNotIn("abc.def", message)
        self.assertNotIn("zzz", message)
        self.assertIn("Bearer ***", message)
        self.assertTrue(masquer("x" * 1000).endswith("…"))

    def test_error_keeps_type_status_and_original_message(self):
        class SDKError(Exception):
            status_code = 429

        with patch.dict(os.environ, {"MISTRAL_API_KEY": KEY}):
            error = api_error("chat", SDKError(f"Rate limit exceeded for {KEY}"))
        self.assertEqual(str(error), "Mistral chat request failed (SDKError, HTTP 429): Rate limit exceeded for ***")

    def test_models_raise_masked_errors_and_use_sdk_retries(self):
        with patch.dict(os.environ, {"MISTRAL_API_KEY": KEY}):
            models = Models(chat_model="m")
            self.assertIs(models.client.sdk_configuration.retry_config, RETRY)
            self.assertEqual(RETRY.status_codes_override, ["429", "5XX"])
            self.assertTrue(RETRY.retry_connection_errors)
            with patch.object(models.client.embeddings, "create", side_effect=RuntimeError(f"401 key {KEY}")):
                with self.assertRaisesRegex(ValueError, r"RuntimeError\): 401 key \*\*\*$"):
                    models.embed(["q"])


class AnswerRetryTests(unittest.TestCase):
    matches = [Match(Chunk("1", "a.pdf", 1, "Texte"), 0.9)]

    def test_invalid_answer_is_retried_once_with_the_reason(self):
        chat = Mock(side_effect=['{"found": true, "answer": "Voir [S7]."}', '{"found": true, "answer": "Voir [S1]."}'])
        answer, sources = generate_answer("Q ?", self.matches, chat)
        self.assertEqual((answer, list(sources)), ("Voir [S1].", ["S1"]))
        self.assertEqual(chat.call_count, 2)
        correction = json.loads(chat.call_args.args[1])["correction"]
        self.assertIn("unknown citation", correction)
        self.assertIn("S1", correction)
        self.assertNotIn("correction", json.loads(chat.call_args_list[0].args[1]))

    def test_second_invalid_answer_is_an_error(self):
        chat = Mock(return_value="pas du JSON")
        with self.assertRaises(InvalidAnswer):
            generate_answer("Q ?", self.matches, chat)
        self.assertEqual(chat.call_count, 2)

    def test_api_errors_are_not_retried_here(self):
        chat = Mock(side_effect=ValueError("Mistral chat request failed (SDKError, HTTP 500): boom"))
        with self.assertRaisesRegex(ValueError, "HTTP 500"):
            generate_answer("Q ?", self.matches, chat)
        self.assertEqual(chat.call_count, 1)


class ResearchCallTests(unittest.TestCase):
    def test_all_questions_are_embedded_in_one_call(self):
        with tempfile.TemporaryDirectory() as directory:
            build_index(Path(directory), "model", [Chunk("1", "a.pdf", 1, "Texte")], Mock(return_value=[[1, 0]]))
            embed = Mock(return_value=[[1, 0], [0.5, 0.5]])
            chat = Mock(return_value='{"found": true, "answer": "Voir [S1]."}')
            context = {"requetes": ["Q1 ?", "Q2 ?", " Q1 ? "], "themes": [], "niveaux": [], "langue": "fr"}
            findings = research(context, embedding_model="model", embed=embed, chat=chat, index=Path(directory))
        embed.assert_called_once_with(["Q1 ?", "Q2 ?"])
        self.assertEqual([f.question for f in findings], ["Q1 ?", "Q2 ?"])

    def test_shared_mistral_entry_point(self):
        with tempfile.TemporaryDirectory() as directory:
            build_index(Path(directory), "mistral-embed", [Chunk("1", "a.pdf", 1, "Texte")], Mock(return_value=[[1, 0]]))
            context = {"requetes": ["Q ?"], "themes": [], "niveaux": [], "langue": "fr"}
            with (
                patch("bellai.config.Models.embed", return_value=[[1, 0]]) as embed,
                patch("bellai.config.Models.chat", return_value='{"found": true, "answer": "Voir [S1]."}'),
            ):
                [finding] = research_with_mistral(context, index=Path(directory), top_k=1)
        embed.assert_called_once_with(["Q ?"])
        self.assertEqual(finding.answer, "Voir [S1].")


STORIES = {
    "description": "test",
    "date_reference": "2026-11-20",
    "stories": [
        {
            "id": "A", "recit": "Licencié", "clarification_attendue": False,
            "attendu": {"cas_usage": ["licenciement"], "date_notification_licenciement": "2026-11-03",
                        "urgence": "moyenne ou haute", "motif_invoque": "retards répétés", "salaire_brut_mensuel": 3100},
            "doit_rester_null": ["age", "region_domicile"],
        },
        {
            "id": "B", "recit": "Chômage", "clarification_attendue": True, "reponses_clarification": ["4000"],
            "attendu": {"cas_usage": ["chomage"], "region_domicile": "wallonie"},
            "doit_rester_null": ["categorie"],
        },
    ],
}


def fake_extracteur(prompts: list):
    """A : licenciement complet (âge inventé) ; B : chômage, région fournie après clarification."""
    def extraire(messages):
        system = messages[0][1]
        prompts.append(system)
        texts = [m[1] if isinstance(m, tuple) else m.content for m in messages[1:]]
        if texts[0] == "Licencié":
            return CaseFile(cas_usage=["licenciement"], date_debut_contrat=date(2020, 1, 1),
                            date_notification_licenciement=date(2026, 11, 5), categorie="employe",
                            salaire_brut_mensuel=3100.0, urgence="haute",
                            motif_invoque="Des retards répétés le matin", age=41)
        complet = "4000" in texts
        return CaseFile(cas_usage=["chomage"], age=30, date_fin_contrat=date(2026, 10, 31),
                        code_postal_domicile="4000" if complet else None)
    return extraire


class EvaluationTests(unittest.TestCase):
    def test_comparison_rules(self):
        self.assertTrue(evaluation.conforme("date_debut_contrat", "2026-11-03", "2026-11-09"))
        self.assertFalse(evaluation.conforme("date_debut_contrat", "2026-11-03", "2026-12-03"))
        self.assertTrue(evaluation.conforme("cas_usage", ["a", "b"], ["b", "a"]))
        self.assertTrue(evaluation.conforme("urgence", "moyenne ou haute", "haute"))
        self.assertFalse(evaluation.conforme("urgence", "haute", "moyenne"))
        self.assertTrue(evaluation.conforme("motif_invoque", "raisons économiques", "Raisons economiques du site"))
        self.assertTrue(evaluation.conforme("motif_grave", True, True))
        self.assertFalse(evaluation.conforme("motif_grave", True, None))
        self.assertTrue(evaluation.conforme("salaire_brut_mensuel", 3100, 3100.0))

    def test_run_and_score_with_a_fake_extractor(self):
        prompts = []
        resultats = evaluation.executer_tout(STORIES["stories"], fake_extracteur(prompts), date(2026, 11, 20))
        self.assertTrue(all("2026-11-20" in p for p in prompts))  # date de référence injectée
        self.assertEqual(resultats["B"]["tours_clarification"], 1)
        rapport = evaluation.scorer(STORIES["stories"], resultats)
        self.assertEqual(rapport["precision_par_champ"]["cas_usage"], {"corrects": 2, "total": 2, "precision": 1.0})
        self.assertEqual(rapport["precision_par_champ"]["region_domicile"]["corrects"], 1)
        self.assertEqual(rapport["champs_inventes"], [{"id": "A", "champ": "age", "obtenu": 41}])
        self.assertEqual(rapport["clarification"], {"corrects": 2, "total": 2})
        self.assertEqual(rapport["erreurs"], [])

    def test_save_then_rescore_without_api(self):
        with tempfile.TemporaryDirectory() as directory:
            stories, saved = Path(directory) / "stories.json", Path(directory) / "out.json"
            stories.write_text(json.dumps(STORIES), encoding="utf-8")
            with (
                patch.object(evaluation, "extracteur_pour", return_value=fake_extracteur([])) as factory,
                redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(evaluation.main(["--stories", str(stories), "--save", str(saved)]), 0)
            factory.assert_called_once_with("mistral")
            stdout = io.StringIO()
            with patch.object(evaluation, "extracteur_pour") as factory, redirect_stdout(stdout):
                self.assertEqual(evaluation.main(["--stories", str(stories), "--from", str(saved), "--json"]), 0)
            factory.assert_not_called()
            rapport = json.loads(stdout.getvalue())
            self.assertEqual(len(rapport["champs_inventes"]), 1)

    def test_api_failure_is_reported_not_raised(self):
        resultats = evaluation.executer_tout(STORIES["stories"][:1], Mock(side_effect=RuntimeError("down")),
                                             date(2026, 11, 20))
        rapport = evaluation.scorer(STORIES["stories"][:1], resultats)
        self.assertEqual(rapport["non_evalues"][0]["id"], "A")

    def test_real_story_file_fields_exist_in_the_schema(self):
        _, stories = evaluation.charger()
        champs = set(CaseFile.model_fields)
        for story in stories:
            with self.subTest(story=story["id"]):
                self.assertLessEqual(set(story["attendu"]) | set(story["doit_rester_null"]), champs)


if __name__ == "__main__":
    unittest.main()
