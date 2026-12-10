import unittest
from datetime import date

from bellai.agents.intake_agent import build_graph
from bellai.agents.intake_agent.graph import preavis_du_dossier
from bellai.agents.intake_agent.normalisation import region_depuis_code_postal
from bellai.agents.intake_agent.schema import CaseFile
from bellai.tools import compute_notice_period, detect_region
from bellai.tools.notice import debut_preavis, semaines_employeur, semaines_travailleur

# Valeurs validées par l'équipe (ancienneté en mois au début du préavis → semaines).
EMPLOYEUR_VALIDE = {
    6: 6, 11: 7, 23: 11, 24: 12, 42: 13, 59: 15,
    5 * 12: 18, 10 * 12: 33, 19 * 12: 60, 20 * 12: 62, 21 * 12: 63, 25 * 12: 67,
}
# Grille du § 2 reprise du texte du corpus (pas encore validée par l'équipe).
TRAVAILLEUR_CORPUS = {
    0: 1, 5: 1, 6: 3, 11: 3, 12: 4, 18: 5, 24: 6, 47: 6, 48: 7, 60: 9, 72: 10, 84: 12, 95: 12, 96: 13, 300: 13,
}


class NoticePeriodTests(unittest.TestCase):
    def test_employer_grid_matches_validated_values(self):
        for mois, semaines in EMPLOYEUR_VALIDE.items():
            with self.subTest(mois=mois):
                self.assertEqual(semaines_employeur(mois), semaines)

    def test_worker_grid_matches_corpus_text(self):
        for mois, semaines in TRAVAILLEUR_CORPUS.items():
            with self.subTest(mois=mois):
                self.assertEqual(semaines_travailleur(mois), semaines)

    def test_notice_starts_on_the_monday_after_the_notification_week(self):
        self.assertEqual(debut_preavis(date(2026, 3, 4)), date(2026, 3, 9))   # mercredi
        self.assertEqual(debut_preavis(date(2026, 3, 2)), date(2026, 3, 9))   # lundi
        self.assertEqual(debut_preavis(date(2026, 3, 8)), date(2026, 3, 9))   # dimanche

    def test_seniority_is_measured_when_the_notice_starts(self):
        # Notification le mercredi 4/3/2026, préavis le lundi 9/3 : 4 ans 11 mois → 15 semaines.
        result = compute_notice_period(date(2021, 3, 10), date(2026, 3, 4), "employeur")
        self.assertEqual(result["statut"], "calcule")
        self.assertEqual(result["debut_preavis"], "2026-03-09")
        self.assertEqual(result["anciennete_mois"], 59)
        self.assertEqual(result["semaines"], 15)
        self.assertIn("law_1978 art. 37/2 § 1er", result["articles"])
        # Un jour plus tôt, la cinquième année est complète au début du préavis : 18 semaines.
        self.assertEqual(compute_notice_period(date(2021, 3, 9), date(2026, 3, 4), "employeur")["semaines"], 18)

    def test_worker_notice(self):
        result = compute_notice_period(date(2020, 1, 6), date(2026, 3, 4), "travailleur")
        self.assertEqual((result["anciennete_mois"], result["semaines"]), (74, 10))
        self.assertIn("law_1978 art. 37/2 § 2", result["articles"])

    def test_out_of_scope_cases_return_a_reason_instead_of_a_value(self):
        avant_2014 = compute_notice_period(date(2010, 5, 1), date(2026, 3, 4), "employeur")
        self.assertEqual((avant_2014["statut"], avant_2014["semaines"]), ("hors_perimetre", None))
        self.assertIn("1er janvier 2014", avant_2014["raison"])
        # Moins de six mois, congé par l'employeur : le corpus (1 semaine) contredit la valeur
        # légale communiquée (5 semaines à 5 mois) ; aucune valeur inventée.
        court = compute_notice_period(date(2025, 10, 1), date(2026, 3, 4), "employeur")
        self.assertEqual((court["statut"], court["anciennete_mois"], court["semaines"]), ("hors_perimetre", 5, None))
        self.assertIn("à confirmer", court["raison"])

    def test_invalid_inputs_are_refused(self):
        with self.assertRaises(ValueError):
            compute_notice_period(date(2026, 3, 4), date(2025, 1, 1), "employeur")
        with self.assertRaises(ValueError):
            compute_notice_period(date(2020, 1, 1), date(2026, 3, 4), "les deux")  # type: ignore[arg-type]


class RegionTests(unittest.TestCase):
    def test_region_language_and_office(self):
        self.assertEqual(detect_region("4000"), {"region": "wallonie", "langues": ["fr"], "organisme": "Forem"})
        self.assertEqual(detect_region("1050 Ixelles"),
                         {"region": "bruxelles", "langues": ["fr", "nl"], "organisme": "Actiris"})
        self.assertEqual(detect_region("9000"), {"region": "flandre", "langues": ["nl"], "organisme": "VDAB"})
        self.assertEqual(detect_region("4700"),
                         {"region": "communaute_germanophone", "langues": ["de"], "organisme": "ADG"})
        self.assertEqual(detect_region(None), {"region": "inconnu", "langues": [], "organisme": None})

    def test_reuses_intake_postal_code_rules(self):
        for code in ("1000", "1300", "1500", "3999", "4699", "4750", "8000", "0999", "x"):
            with self.subTest(code=code):
                self.assertEqual(detect_region(code)["region"], region_depuis_code_postal(code))


class IntakeIntegrationTests(unittest.TestCase):
    def dismissal(self, **fields):
        return CaseFile(
            cas_usage=["licenciement"], categorie="employe", salaire_brut_mensuel=3000,
            date_debut_contrat=date(2021, 3, 10), date_notification_licenciement=date(2026, 3, 4), **fields,
        )

    def test_dismissal_case_gets_its_notice_period_in_the_graph_state(self):
        app = build_graph(extracteur=lambda _: self.dismissal())
        config = {"configurable": {"thread_id": "preavis"}}
        out = app.invoke({"messages": [("user", "Licencié")]}, config)
        self.assertEqual(out["preavis"]["semaines"], 15)
        self.assertIsNone(out["organisme_regional"])

    def test_fixed_term_contract_and_protection(self):
        self.assertEqual(preavis_du_dossier(self.dismissal(type_contrat="CDD"))["statut"], "hors_perimetre")
        protege = preavis_du_dossier(self.dismissal(protection_speciale=["grossesse"]))
        self.assertEqual(protege["semaines"], 15)
        self.assertIn("grossesse", protege["hypotheses"][-1])
        self.assertIsNone(preavis_du_dossier(CaseFile(cas_usage=["licenciement"])))

    def test_unemployment_case_gets_the_regional_office(self):
        case = CaseFile(cas_usage=["chomage"], code_postal_domicile="4000", age=40, date_fin_contrat=date(2026, 1, 31))
        app = build_graph(extracteur=lambda _: case)
        out = app.invoke({"messages": [("user", "Chômage")]}, {"configurable": {"thread_id": "chomage"}})
        self.assertEqual(out["organisme_regional"]["organisme"], "Forem")
        self.assertIsNone(out["preavis"])


if __name__ == "__main__":
    unittest.main()
