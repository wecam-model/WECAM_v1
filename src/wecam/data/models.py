from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any
from wecam.equations import method_version


@dataclass(frozen=True)
class Activity:
    activity_id: str
    stage: str
    sector: str
    process_id: str
    province: str
    year: int
    water_m3: float | None


@dataclass(frozen=True)
class Component:
    component_id: str
    activity_id: str
    component_name: str
    water_m3: float | None


@dataclass(frozen=True)
class Parameter:
    parameter_id: str
    name: str
    process_id: str
    province: str
    year: int | None
    carrier: str
    component: str
    value: float | None
    unit: str


@dataclass(frozen=True)
class EnergyShare:
    share_id: str
    process_id: str
    group: str
    carrier: str
    share: float
    province: str = ""
    year: int | None = None


@dataclass(frozen=True)
class EnergyResult:
    energy_id: str
    activity_id: str
    stage: str
    sector: str
    process_id: str
    province: str
    year: int
    component: str
    carrier: str
    energy_value: float
    unit: str
    energy_gj: float
    formula_id: str
    parameter_ids: str
    quality_status: str = "calculated"
    notes: str = ""

    def as_row(self) -> dict[str, Any]:
        return {**asdict(self), "method_version": method_version(self.formula_id)}


@dataclass(frozen=True)
class EmissionResult:
    emission_id: str
    activity_id: str
    energy_id: str
    stage: str
    sector: str
    process_id: str
    province: str
    year: int
    component: str
    scope: str
    gas: str
    carrier: str
    emissions_kg_co2e: float
    emissions_mt_co2e: float
    formula_id: str
    parameter_ids: str
    quality_status: str = "calculated"
    notes: str = ""

    def as_row(self) -> dict[str, Any]:
        return {**asdict(self), "method_version": method_version(self.formula_id)}
