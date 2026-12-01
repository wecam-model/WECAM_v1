"""Model constants and absolute physical bounds."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

from wecam.exceptions import DataContractError


@dataclass(frozen=True)
class ModelParameter:
    parameter_id: str
    name: str
    value: float
    unit: str


REQUIRED_CONSTANTS = {
    "water_density_kg_m3", "boiler_water_loss_fraction", "once_through_cooling_intensity",
    "kitchen_factor", "plant_treatment_fraction", "sludge_mass_kg_per_m3",
    "sludge_bod_equivalent_factor", "protein_nitrogen_fraction", "non_consumption_factor",
    "household_nitrogen_factor", "industrial_commercial_nitrogen_factor", "gwp_ch4", "gwp_n2o",
}


def load_boiler_efficiency_bounds(path: Path) -> dict[str, object]:
    try:
        bounds = json.loads(path.read_text(encoding="utf-8"))["boiler_efficiency"]
        minimum, maximum = float(bounds["minimum"]), float(bounds["maximum"])
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise DataContractError(f"Invalid boiler-efficiency bounds: {path}") from exc
    if not (math.isfinite(minimum) and math.isfinite(maximum) and 0 < minimum < maximum <= 1) or bounds.get("unit") != "1":
        raise DataContractError("Efficiency bounds require unit 1 and 0 < minimum < maximum <= 1")
    return {**bounds, "minimum": minimum, "maximum": maximum}


def load_model_parameters(path: Path) -> tuple[dict[str, float], list[ModelParameter]]:
    if not path.is_file():
        raise DataContractError(f"Model parameter table not found: {path}")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    parameters = []
    for row in rows:
        value = float(row["value"])
        if not math.isfinite(value):
            raise DataContractError(f"Non-finite parameter: {row['parameter_name']}")
        parameters.append(ModelParameter("constant:" + row["parameter_name"], row["parameter_name"], value, row["unit"]))
    names = [row.name for row in parameters]
    if len(names) != len(set(names)) or set(names) != REQUIRED_CONSTANTS:
        raise DataContractError("The model constant names are incomplete or duplicated")
    expected_units = {"once_through_cooling_intensity": "kWh/m3", "sludge_mass_kg_per_m3": "kg dry sludge/m3", "sludge_bod_equivalent_factor": "kg BOD/kg dry sludge"}
    for row in parameters:
        if row.name in expected_units and row.unit != expected_units[row.name]:
            raise DataContractError(f"Incorrect unit: {row.name}/{row.unit}")
        if row.name == "once_through_cooling_intensity" and row.value < 0:
            raise DataContractError("Once-through cooling intensity must be non-negative")
    return {row.name: row.value for row in parameters}, parameters
