"""Builds the RAG queries and the theme and region hints of the case file."""

from typing import TypedDict

from .schema import CaseFile

REGIONS = ("wallonie", "bruxelles", "flandre", "communaute_germanophone")

# Theme → which region matters: place of work or residence
#   - unemployment: the competent regional office (Forem / Actiris / VDAB / ADG) depends on residence
#   - hiring / discrimination: the applicable decree depends on the place of work
#   - dismissal: mostly federal, but the place of work matters for regional rules
RELEVANT_REGION = {
    "chomage": "region_domicile",
    "embauche": "region_travail",
    "discrimination": "region_travail",
    "licenciement": "region_travail",
}


class RagContext(TypedDict):
    # Keys stay in French: they are part of the web API's JSON.
    requetes: list[str]          # texts to search for (embeddings)
    themes: list[str]            # themes found in the case file
    niveaux: list[str]           # levels to consider (ue, federal and relevant regions)
    langue: str                  # answer language


def build_rag_context(case: CaseFile) -> RagContext:
    themes = [t for t in case.cas_usage if t != "autre"]

    # EU and federal law apply everywhere; add the regions relevant to the themes.
    levels = dict.fromkeys(("ue", "federal"))
    for theme in themes or ["autre"]:
        field = RELEVANT_REGION.get(theme)
        region = getattr(case, field) if field else "inconnu"
        if region in REGIONS:
            levels[region] = None
        elif region == "inconnu":
            # Unknown region: do not exclude regional documents
            levels.update(dict.fromkeys(REGIONS))

    queries = list(case.questions_juridiques) or list(case.faits_cles)

    return RagContext(requetes=queries, themes=themes, niveaux=list(levels), langue=case.langue)
