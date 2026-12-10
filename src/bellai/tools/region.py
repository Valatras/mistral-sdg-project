"""Région, langue et service régional de l'emploi à partir d'un code postal (aucun appel LLM).

La conversion code postal → région est celle de l'intake (normalisation.py), réutilisée telle
quelle. Ce module ajoute la langue officielle et l'organisme compétent pour l'emploi et le
chômage, qui dépend de la région du domicile.
"""

from __future__ import annotations

from typing import TypedDict

from ..agents.intake_agent.normalisation import region_depuis_code_postal
from ..agents.intake_agent.schema import Region


class InfosRegion(TypedDict):
    region: Region
    langues: list[str]
    organisme: str | None


# Communauté germanophone : l'ADG est compétente pour l'emploi sur son territoire.
_INFOS: dict[str, tuple[list[str], str]] = {
    "wallonie": (["fr"], "Forem"),
    "bruxelles": (["fr", "nl"], "Actiris"),
    "flandre": (["nl"], "VDAB"),
    "communaute_germanophone": (["de"], "ADG"),
}


def infos_region(region: Region) -> InfosRegion:
    langues, organisme = _INFOS.get(region, ([], None))
    return InfosRegion(region=region, langues=list(langues), organisme=organisme)


def detect_region(postal_code: str | None) -> InfosRegion:
    """Ex. « 4000 » → wallonie, ["fr"], Forem ; code inconnu → inconnu, [], None."""
    return infos_region(region_depuis_code_postal(postal_code))
