"""Deterministic post-processing of the CaseFile (no LLM call)."""

import re
from datetime import date

from .schema import CaseFile, Region

# Fields required per use case before handing over to the specialised agents.
REQUIRED_FIELDS: dict[str, list[str]] = {
    "licenciement": ["date_debut_contrat", "date_notification_licenciement", "categorie", "salaire_brut_mensuel"],
    "chomage": ["region_domicile", "age", "date_fin_contrat"],
    "embauche": ["region_travail"],
    "discrimination": ["region_travail"],
}

MAX_QUESTIONS = 3

CLARIFICATION_QUESTIONS: dict[str, dict[str, str]] = {
    "date_debut_contrat": {
        "fr": "Depuis quelle date travaillez-vous (ou travailliez-vous) chez cet employeur ?",
        "nl": "Sinds welke datum werkt (of werkte) u bij deze werkgever?",
    },
    "date_notification_licenciement": {
        "fr": "À quelle date votre licenciement vous a-t-il été notifié ?",
        "nl": "Op welke datum werd uw ontslag u betekend?",
    },
    "categorie": {
        "fr": "Êtes-vous ouvrier ou employé ?",
        "nl": "Bent u arbeider of bediende?",
    },
    "salaire_brut_mensuel": {
        "fr": "Quel est votre salaire brut mensuel (approximatif) ?",
        "nl": "Wat is uw (geschat) bruto maandloon?",
    },
    "region_domicile": {
        "fr": "Dans quelle commune (ou code postal) habitez-vous ?",
        "nl": "In welke gemeente (of postcode) woont u?",
    },
    "region_travail": {
        "fr": "Dans quelle commune (ou code postal) se situe le lieu de travail ?",
        "nl": "In welke gemeente (of postcode) bevindt zich de werkplaats?",
    },
    "age": {
        "fr": "Quel âge avez-vous ?",
        "nl": "Hoe oud bent u?",
    },
    "date_fin_contrat": {
        "fr": "À quelle date votre contrat a-t-il pris (ou prendra-t-il) fin ?",
        "nl": "Op welke datum eindigde (of eindigt) uw contract?",
    },
}


def region_from_postal_code(postal_code: str | None) -> Region:
    """Infers the region from a Belgian postal code."""
    if not postal_code:
        return "inconnu"
    m = re.search(r"\b(\d{4})\b", postal_code)
    if not m:
        return "inconnu"
    code = int(m.group(1))
    if 1000 <= code <= 1299:
        return "bruxelles"
    if 4700 <= code <= 4799:  # German-speaking municipalities (Eupen, Sankt Vith, ...)
        return "communaute_germanophone"
    if 1300 <= code <= 1499 or 4000 <= code <= 7999:
        return "wallonie"
    if 1500 <= code <= 3999 or 8000 <= code <= 9999:
        return "flandre"
    return "inconnu"


def normalise(case: CaseFile, today: date | None = None) -> CaseFile:
    """Fixes and completes the CaseFile with fixed rules."""
    today = today or date.today()
    data = case.model_copy(deep=True)

    # Postal code → region (takes precedence over the LLM's guess)
    for postal_field, region_field in (("code_postal_travail", "region_travail"),
                                       ("code_postal_domicile", "region_domicile")):
        region = region_from_postal_code(getattr(data, postal_field))
        if region != "inconnu":
            setattr(data, region_field, region)

    # Joint committee: keep only the number (e.g. "CP 200" → "200", "124.00" → "124")
    if data.commission_paritaire:
        m = re.search(r"\d{3}(?:\.\d{2})?", data.commission_paritaire)
        committee = m.group(0) if m else None
        if committee and committee.endswith(".00"):
            committee = committee[:-3]
        data.commission_paritaire = committee

    # A contract start date in the future is an extraction error
    if data.date_debut_contrat and data.date_debut_contrat > today:
        data.date_debut_contrat = None

    if data.age is not None and not 14 <= data.age <= 100:
        data.age = None

    return data


def _is_missing(case: CaseFile, field: str) -> bool:
    value = getattr(case, field)
    return value is None or value == "inconnu"


def missing_required_fields(case: CaseFile) -> list[str]:
    missing: list[str] = []
    for use_case in case.cas_usage:
        for field in REQUIRED_FIELDS.get(use_case, []):
            if field not in missing and _is_missing(case, field):
                missing.append(field)
    return missing


def write_questions(missing: list[str], language: str) -> list[str]:
    """Clarification questions (fixed templates, at most MAX_QUESTIONS). French by default."""
    language = language if language in ("fr", "nl") else "fr"
    return [CLARIFICATION_QUESTIONS[f][language] for f in missing[:MAX_QUESTIONS] if f in CLARIFICATION_QUESTIONS]


def full_months(start: date, end: date) -> int:
    """Number of full months between two dates (0 if end precedes start)."""
    months = (end.year - start.year) * 12 + end.month - start.month
    if end.day < start.day:
        months -= 1
    return max(months, 0)


def seniority_months(case: CaseFile, today: date | None = None) -> int | None:
    """Seniority in full months, from the start date to the notification (or to today)."""
    if not case.date_debut_contrat:
        return None
    end = case.date_notification_licenciement or today or date.today()
    return full_months(case.date_debut_contrat, end)
