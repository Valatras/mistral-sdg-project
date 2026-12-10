"""Schema of the structured case file (CaseFile) produced by the intake agent.

It is the contract shared by every agent in the loop: changing it affects the
downstream agents. Field names and values stay in French: they are the data
contract seen by the LLM, the evaluation file and the web API.
"""

from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, Field

Region = Literal["wallonie", "bruxelles", "flandre", "communaute_germanophone", "inconnu"]
UseCase = Literal["embauche", "licenciement", "chomage", "discrimination", "autre"]
Protection = Literal["delegue_syndical", "candidat_delegue", "grossesse", "credit_temps", "maladie"]


class CaseFile(BaseModel):
    """Faits extraits du récit de l'utilisateur. Null / 'inconnu' quand l'info n'est pas donnée."""

    # The class docstring and field descriptions above and below are sent to the LLM as part
    # of the JSON schema: they stay in French, like the prompt.

    langue: Literal["fr", "nl", "en", "de"] = Field("fr", description="Langue du récit")
    cas_usage: list[UseCase] = Field(default_factory=list, description="Domaines juridiques concernés")

    # Employment situation
    statut_emploi: Literal["candidat", "en_poste", "licencie", "demission", "chomeur", "inconnu"] = "inconnu"
    categorie: Literal["ouvrier", "employe", "inconnu"] = Field(
        "inconnu", description="Catégorie de travailleur (ouvrier ou employé)"
    )
    type_contrat: Literal["CDI", "CDD", "travail_nettement_defini", "interim", "inconnu"] = "inconnu"
    commission_paritaire: Optional[str] = Field(
        None, description="Numéro de commission paritaire, ex. '200' ou '124'. Null si non mentionné."
    )
    secteur: Optional[str] = None

    # Region of work (discrimination, regional law) ≠ region of residence (unemployment: Forem/Actiris/VDAB)
    region_travail: Region = "inconnu"
    region_domicile: Region = "inconnu"
    code_postal_travail: Optional[str] = Field(None, description="Code postal belge du lieu de travail")
    code_postal_domicile: Optional[str] = Field(None, description="Code postal belge du domicile")

    # Dates (ISO format, relative dates converted from today's date)
    date_debut_contrat: Optional[date] = None
    date_notification_licenciement: Optional[date] = None
    date_fin_contrat: Optional[date] = None

    salaire_brut_mensuel: Optional[float] = Field(None, description="Salaire brut mensuel en euros")
    age: Optional[int] = None
    protection_speciale: list[Protection] = Field(
        default_factory=list, description="Protections contre le licenciement. Liste vide si aucune."
    )
    motif_invoque: Optional[str] = Field(None, description="Motif de licenciement donné par l'employeur")
    motif_grave: Optional[bool] = Field(None, description="Licenciement pour motif grave ?")

    # For the orchestrator
    questions_juridiques: list[str] = Field(
        default_factory=list, description="Questions de l'utilisateur reformulées en termes juridiques"
    )
    faits_cles: list[str] = Field(default_factory=list)
    urgence: Literal["faible", "moyenne", "haute"] = Field(
        "moyenne", description="'haute' si un délai légal risque d'expirer"
    )
    etat_emotionnel: Optional[str] = Field(
        None, description="Pour adapter le ton uniquement, jamais pour le raisonnement juridique"
    )
