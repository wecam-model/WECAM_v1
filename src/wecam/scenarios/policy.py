"""Annual policy endpoints and the explicitly calibrated public-supply boundary.

Only future years are generated. Historical anchors are read-only observations;
uniform provincial endpoints are scenario assumptions, not provincial forecasts.
"""
from __future__ import annotations

from wecam.exceptions import DataContractError
from wecam.manufacturing.core import fraction


def progress(year: int, anchor_year: int = 2023, end_year: int = 2060) -> float:
    if not anchor_year <= year <= end_year or end_year <= anchor_year:
        raise DataContractError("Year is outside the registered policy trajectory")
    return (year - anchor_year) / (end_year - anchor_year)


def policy_arguments(config: dict, anchor: dict, policy: str, year: int) -> dict:
    """Return kwargs for the same-scenario wastewater and gross-supply kernels."""
    if policy not in {"REF", "WS"}:
        raise DataContractError("Unknown water policy")
    g = progress(year, config["anchor_year"], config["end_year"])
    ell0 = fraction(float(anchor["leakage_fraction_2023"]), "anchor physical loss")
    ell1 = fraction(config["leakage_2060"][policy], "2060 physical loss")
    if ell1 >= 1:
        raise DataContractError("Public supply loss must be below one")
    r0 = fraction(config["recycled_fraction_2023"], "recycled anchor")
    r1 = fraction(config["recycled_fraction_2060"][policy], "2060 recycled fraction")
    return dict(recycled_fraction=r0 + (r1-r0)*g,
                leakage_fraction=ell0 + (ell1-ell0)*g,
                anchor_leakage_fraction=ell0)
