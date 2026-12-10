"""Region, language and regional employment office from a postal code (no LLM call).

The postal code → region conversion is the intake's (normalisation.py), reused as is. This
module adds the official language and the office in charge of employment and unemployment,
which depends on the region of residence.
"""

from __future__ import annotations

from typing import TypedDict

from ..agents.intake_agent.normalisation import region_from_postal_code
from ..agents.intake_agent.schema import Region


class RegionInfo(TypedDict):
    region: Region
    langues: list[str]
    organisme: str | None


# German-speaking Community: the ADG is in charge of employment on its territory.
_REGION_INFO: dict[str, tuple[list[str], str]] = {
    "wallonie": (["fr"], "Forem"),
    "bruxelles": (["fr", "nl"], "Actiris"),
    "flandre": (["nl"], "VDAB"),
    "communaute_germanophone": (["de"], "ADG"),
}


def region_info(region: Region) -> RegionInfo:
    languages, office = _REGION_INFO.get(region, ([], None))
    return RegionInfo(region=region, langues=list(languages), organisme=office)


def detect_region(postal_code: str | None) -> RegionInfo:
    """E.g. "4000" → wallonie, ["fr"], Forem; unknown code → inconnu, [], None."""
    return region_info(region_from_postal_code(postal_code))
