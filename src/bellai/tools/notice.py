"""Notice period calculation (law of 3 July 1978, art. 37/1, 37/2 and 37/4).

Fixed function: no LLM call. The grid comes from the text of article 37/2 in the corpus
(fichier_rag/, version of 1 August 2026), validated by the team. The only discrepancy:
- under six months of seniority, notice given by the employer: the corpus says "one week",
  the legal value given by the team is 5 weeks at 5 months. The other brackets under six
  months are not known: the calculation returns "out of scope" rather than an invented value.

Scope (step 4, option A): contracts that started on or after 1 January 2014, notice given by
the employer (§ 1) or by the worker (§ 2). Out of scope: earlier contracts (two-part
calculation, law of 26 December 2013, art. 67 to 69, whose rules as of 31/12/2013 are not in
the corpus), retirement (art. 37/6), RCC (art. 37/11), counter-notice (§ 3), serious
misconduct, fixed-term contracts. The end date of the notice is not calculated: it depends on
suspensions (art. 37/7, 38).
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Literal, NotRequired, TypedDict

from ..agents.intake_agent.normalisation import full_months

Initiator = Literal["employeur", "travailleur"]
SINGLE_STATUS_DATE = date(2014, 1, 1)
SOURCE = "law_1978"

# Assumptions the signature cannot check: shown with the result.
ASSUMPTIONS = (
    "contrat à durée indéterminée ayant pris cours à partir du 1er janvier 2014",
    "ni motif grave, ni pension (art. 37/6), ni RCC (art. 37/11), ni contre-préavis (art. 37/2, § 3)",
    "date de fin non calculée : elle dépend des suspensions (art. 37/7 et 38)",
)

# (minimum seniority in months, weeks), in increasing order; art. 37/2, § 1.
EMPLOYER_GRID = (
    (6, 6), (9, 7), (12, 8), (15, 9), (18, 10), (21, 11), (24, 12), (36, 13), (48, 15),
)
# Art. 37/2, § 2 (corpus text).
WORKER_GRID = (
    (0, 1), (6, 3), (12, 4), (18, 5), (24, 6), (48, 7), (60, 9), (72, 10), (84, 12), (96, 13),
)


class NoticePeriod(TypedDict):
    statut: Literal["calcule", "hors_perimetre"]
    initiateur: Initiator
    debut_preavis: str                # YYYY-MM-DD, Monday after the notification week
    anciennete_mois: int              # when the notice starts (art. 37/4)
    semaines: int | None
    articles: list[str]
    raison: NotRequired[str]          # if out of scope
    hypotheses: list[str]


def notice_start(notification: date) -> date:
    """Art. 37/1: the notice starts on the Monday after the week of the notification."""
    return notification + timedelta(days=7 - notification.weekday())


def _grid_step(grid: tuple[tuple[int, int], ...], months: int) -> int:
    return next(weeks for minimum, weeks in reversed(grid) if months >= minimum)


def employer_weeks(months: int) -> int:
    """Art. 37/2, § 1, from six months of seniority."""
    if months < 6:
        raise ValueError("The grid under six months is still to be confirmed.")
    years = months // 12
    if years < 5:
        return _grid_step(EMPLOYER_GRID, months)
    # From five years: three weeks per started year (5 years → 18, 19 years → 60),
    # then two weeks for the twentieth (20 years → 62), then one week per year.
    if years < 20:
        return 15 + 3 * (years - 4)
    return 62 + (years - 20)


def worker_weeks(months: int) -> int:
    """Art. 37/2, § 2."""
    return _grid_step(WORKER_GRID, months)


def compute_notice_period(start_date: date, notice_date: date, initiated_by: Initiator) -> NoticePeriod:
    """Notice period in weeks, or "out of scope" with the reason."""
    if initiated_by not in ("employeur", "travailleur"):
        raise ValueError('initiated_by must be "employeur" or "travailleur".')
    if notice_date < start_date:
        raise ValueError("The notification precedes the start of the contract.")
    start = notice_start(notice_date)
    months = full_months(start_date, start)
    paragraph = "§ 1er" if initiated_by == "employeur" else "§ 2"
    result = NoticePeriod(
        statut="calcule", initiateur=initiated_by, debut_preavis=start.isoformat(),
        anciennete_mois=months, semaines=None,
        articles=[f"{SOURCE} art. 37/1", f"{SOURCE} art. 37/2 {paragraph}", f"{SOURCE} art. 37/4"],
        hypotheses=list(ASSUMPTIONS),
    )
    if start_date < SINGLE_STATUS_DATE:
        return {**result, "statut": "hors_perimetre", "raison": (
            "Contrat antérieur au 1er janvier 2014 : calcul en deux parties (loi du 26 décembre 2013, "
            "art. 67 à 69) non couvert."
        )}
    if initiated_by == "employeur" and months < 6:
        return {**result, "statut": "hors_perimetre", "raison": (
            "Moins de six mois d'ancienneté : la grille du corpus (« une semaine ») diffère de la valeur "
            "légale communiquée ; tranches à confirmer."
        )}
    weeks = employer_weeks(months) if initiated_by == "employeur" else worker_weeks(months)
    return {**result, "semaines": weeks}
