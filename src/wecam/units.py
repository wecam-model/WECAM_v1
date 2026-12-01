from __future__ import annotations

import math

from .exceptions import DataContractError

KWH_TO_GJ = 0.0036
J_PER_KWH = 3_600_000.0
J_PER_GJ = 1_000_000_000.0
KJ_PER_GJ = 1_000_000.0
KG_CO2E_PER_MT = 1_000_000_000.0


def require_finite_nonnegative(value: float, name: str, *, allow_zero: bool = True) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise DataContractError(f"{name} must be finite, got {value!r}")
    if value < 0 or (not allow_zero and value == 0):
        qualifier = "positive" if not allow_zero else "non-negative"
        raise DataContractError(f"{name} must be {qualifier}, got {value!r}")
    return value


def kwh_to_gj(value_kwh: float) -> float:
    return require_finite_nonnegative(value_kwh, "electricity_kwh") * KWH_TO_GJ


def gj_to_kwh(value_gj: float) -> float:
    return require_finite_nonnegative(value_gj, "energy_gj") / KWH_TO_GJ


def joule_to_carrier_energy(value_j: float, carrier: str) -> tuple[float, str]:
    value_j = require_finite_nonnegative(value_j, "energy_j")
    if carrier == "ELC":
        return value_j / J_PER_KWH, "kWh"
    return value_j / J_PER_GJ, "GJ"


def kg_co2e_to_mt(value_kg: float) -> float:
    if not math.isfinite(float(value_kg)):
        raise DataContractError(f"emissions_kg_co2e must be finite, got {value_kg!r}")
    return float(value_kg) / KG_CO2E_PER_MT

