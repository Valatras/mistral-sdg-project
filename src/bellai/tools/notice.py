"""Calcul du délai de préavis (loi du 3 juillet 1978, art. 37/1, 37/2 et 37/4).

Fonction fixe : aucun appel LLM. La grille vient du texte de l'article 37/2 du corpus
(fichier_rag/, version du 1er août 2026), validée par l'équipe. Le seul écart :
- moins de six mois d'ancienneté, congé par l'employeur : le corpus indique « une semaine »,
  la valeur légale donnée par l'équipe est 5 semaines à 5 mois. Les autres tranches de moins
  de six mois ne sont pas connues : le calcul renvoie « hors périmètre » plutôt qu'une valeur
  inventée.

Périmètre (étape 4, option A) : contrats ayant pris cours à partir du 1er janvier 2014,
congé donné par l'employeur (§ 1er) ou par le travailleur (§ 2). Hors périmètre : contrats
antérieurs (calcul en deux parties, loi du 26 décembre 2013, art. 67 à 69, dont les règles au
31/12/2013 ne sont pas dans le corpus), pension (art. 37/6), RCC (art. 37/11), contre-préavis
(§ 3), motif grave, contrat à durée déterminée. La date de fin du préavis n'est pas calculée :
elle dépend des suspensions (art. 37/7, 38).
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Literal, NotRequired, TypedDict

from ..agents.intake_agent.normalisation import mois_complets

Initiateur = Literal["employeur", "travailleur"]
STATUT_UNIQUE = date(2014, 1, 1)
SOURCE = "law_1978"

# Hypothèses que la signature ne permet pas de vérifier : à afficher avec le résultat.
HYPOTHESES = (
    "contrat à durée indéterminée ayant pris cours à partir du 1er janvier 2014",
    "ni motif grave, ni pension (art. 37/6), ni RCC (art. 37/11), ni contre-préavis (art. 37/2, § 3)",
    "date de fin non calculée : elle dépend des suspensions (art. 37/7 et 38)",
)

# (ancienneté minimale en mois, semaines), par ordre croissant ; art. 37/2, § 1er.
GRILLE_EMPLOYEUR = (
    (6, 6), (9, 7), (12, 8), (15, 9), (18, 10), (21, 11), (24, 12), (36, 13), (48, 15),
)
# Art. 37/2, § 2 (texte du corpus).
GRILLE_TRAVAILLEUR = (
    (0, 1), (6, 3), (12, 4), (18, 5), (24, 6), (48, 7), (60, 9), (72, 10), (84, 12), (96, 13),
)


class Preavis(TypedDict):
    statut: Literal["calcule", "hors_perimetre"]
    initiateur: Initiateur
    debut_preavis: str                # AAAA-MM-JJ, lundi qui suit la semaine de notification
    anciennete_mois: int              # au début du préavis (art. 37/4)
    semaines: int | None
    articles: list[str]
    raison: NotRequired[str]          # si hors périmètre
    hypotheses: list[str]


def debut_preavis(notification: date) -> date:
    """Art. 37/1 : le préavis prend cours le lundi suivant la semaine de la notification."""
    return notification + timedelta(days=7 - notification.weekday())


def _palier(grille: tuple[tuple[int, int], ...], mois: int) -> int:
    return next(semaines for minimum, semaines in reversed(grille) if mois >= minimum)


def semaines_employeur(mois: int) -> int:
    """Art. 37/2, § 1er, à partir de six mois d'ancienneté."""
    if mois < 6:
        raise ValueError("Grille de moins de six mois à confirmer.")
    ans = mois // 12
    if ans < 5:
        return _palier(GRILLE_EMPLOYEUR, mois)
    # À partir de cinq ans : trois semaines par année entamée (5 ans → 18, 19 ans → 60),
    # puis deux semaines pour la vingtième (20 ans → 62), puis une semaine par année.
    if ans < 20:
        return 15 + 3 * (ans - 4)
    return 62 + (ans - 20)


def semaines_travailleur(mois: int) -> int:
    """Art. 37/2, § 2."""
    return _palier(GRILLE_TRAVAILLEUR, mois)


def compute_notice_period(start_date: date, notice_date: date, initiated_by: Initiateur) -> Preavis:
    """Délai de préavis en semaines, ou « hors périmètre » avec la raison."""
    if initiated_by not in ("employeur", "travailleur"):
        raise ValueError("initiated_by doit valoir « employeur » ou « travailleur ».")
    if notice_date < start_date:
        raise ValueError("La notification précède le début du contrat.")
    debut = debut_preavis(notice_date)
    mois = mois_complets(start_date, debut)
    paragraphe = "§ 1er" if initiated_by == "employeur" else "§ 2"
    resultat = Preavis(
        statut="calcule", initiateur=initiated_by, debut_preavis=debut.isoformat(),
        anciennete_mois=mois, semaines=None,
        articles=[f"{SOURCE} art. 37/1", f"{SOURCE} art. 37/2 {paragraphe}", f"{SOURCE} art. 37/4"],
        hypotheses=list(HYPOTHESES),
    )
    if start_date < STATUT_UNIQUE:
        return {**resultat, "statut": "hors_perimetre", "raison": (
            "Contrat antérieur au 1er janvier 2014 : calcul en deux parties (loi du 26 décembre 2013, "
            "art. 67 à 69) non couvert."
        )}
    if initiated_by == "employeur" and mois < 6:
        return {**resultat, "statut": "hors_perimetre", "raison": (
            "Moins de six mois d'ancienneté : la grille du corpus (« une semaine ») diffère de la valeur "
            "légale communiquée ; tranches à confirmer."
        )}
    semaines = semaines_employeur(mois) if initiated_by == "employeur" else semaines_travailleur(mois)
    return {**resultat, "semaines": semaines}
