"""Fonctions métier déterministes (aucun appel LLM), appelées par le code."""

from .notice import Preavis, compute_notice_period
from .region import InfosRegion, detect_region, infos_region

__all__ = ["InfosRegion", "Preavis", "compute_notice_period", "detect_region", "infos_region"]
