"""Deterministic domain functions (no LLM call), called by the code."""

from .notice import NoticePeriod, compute_notice_period
from .region import RegionInfo, detect_region, region_info

__all__ = ["NoticePeriod", "RegionInfo", "compute_notice_period", "detect_region", "region_info"]
