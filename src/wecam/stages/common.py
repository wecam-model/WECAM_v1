from __future__ import annotations

import hashlib
from collections.abc import Iterable

from ..data.models import Activity, EmissionResult, EnergyResult, Parameter
from ..exceptions import DataContractError
from ..data_io.normalized import NormalizedStore
from ..units import kg_co2e_to_mt, kwh_to_gj, require_finite_nonnegative


def stable_id(prefix: str, *parts: object, length: int = 20) -> str:
    payload = "|".join("" if part is None else str(part) for part in parts)
    return f"{prefix}_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:length].upper()}"


def energy_record(
    activity: Activity,
    *,
    component: str,
    carrier: str,
    value: float,
    unit: str,
    formula_id: str,
    parameter_ids: Iterable[str] = (),
    notes: str = "",
) -> EnergyResult:
    value = require_finite_nonnegative(value, f"{activity.activity_id}/{component}/{carrier}")
    expected = "kWh" if carrier == "ELC" else "GJ"
    if unit != expected:
        raise DataContractError(f"Carrier {carrier} requires {expected}, got {unit}")
    energy_gj = kwh_to_gj(value) if unit == "kWh" else value
    energy_id = stable_id("ENE", activity.activity_id, component, carrier, formula_id)
    return EnergyResult(
        energy_id=energy_id,
        activity_id=activity.activity_id,
        stage=activity.stage,
        sector=activity.sector,
        process_id=activity.process_id,
        province=activity.province,
        year=activity.year,
        component=component,
        carrier=carrier,
        energy_value=value,
        unit=unit,
        energy_gj=energy_gj,
        formula_id=formula_id,
        parameter_ids="|".join(sorted(set(parameter_ids))),
        notes=notes,
    )


def energy_from_intensity(
    activity: Activity,
    water_m3: float,
    parameter: Parameter,
    *,
    component: str,
    formula_id: str,
    multiplier: float = 1.0,
    extra_parameter_ids: Iterable[str] = (),
    notes: str = "",
) -> EnergyResult:
    water_m3 = require_finite_nonnegative(water_m3, f"{activity.activity_id}/water_m3")
    multiplier = require_finite_nonnegative(multiplier, f"{activity.activity_id}/multiplier")
    if parameter.value is None:
        raise DataContractError(f"Missing value for parameter {parameter.parameter_id}")
    if parameter.unit == "kWh/m3":
        unit = "kWh"
    elif parameter.unit == "GJ/m3":
        unit = "GJ"
    else:
        raise DataContractError(
            f"Energy intensity {parameter.parameter_id} has unsupported unit {parameter.unit}"
        )
    return energy_record(
        activity,
        component=component,
        carrier=parameter.carrier,
        value=water_m3 * multiplier * parameter.value,
        unit=unit,
        formula_id=formula_id,
        parameter_ids=[parameter.parameter_id, *extra_parameter_ids],
        notes=notes,
    )


def indirect_emission(energy: EnergyResult, store: NormalizedStore) -> EmissionResult:
    if energy.carrier == "ELC":
        factor = store.grid_factor(energy.province, energy.year)
        if factor.unit != "kg CO2e/kWh":
            raise DataContractError(f"Grid factor {factor.parameter_id} has unit {factor.unit}")
        value = energy.energy_value * float(factor.value)
    else:
        factor = store.fuel_factor(energy.carrier)
        if factor.unit != "kg CO2e/GJ":
            raise DataContractError(f"Fuel factor {factor.parameter_id} has unit {factor.unit}")
        value = energy.energy_value * float(factor.value)
    emission_id = stable_id("EMI", energy.energy_id, "energy_indirect")
    if energy.stage == "WA":
        emission_formula = {
            "WA_1_1": "WA_STORAGE_EMISSIONS", "WA_1_3": "WA_LIFTING_EMISSIONS", "WA_2": "WA_GROUNDWATER_EMISSIONS", "WA_3": "WA_TRANSFER_EMISSIONS",
        }[energy.process_id]
    elif energy.stage == "WTD":
        emission_formula = {
            "WTD_1": "WTD_CONVENTIONAL_EMISSIONS", "WTD_2": "WTD_RECYCLED_EMISSIONS", "WTD_3": "WTD_DESALINATION_EMISSIONS",
            "WTD_4": "WTD_RAINWATER_EMISSIONS", "WTD_5": "WTD_DISTRIBUTION_EMISSIONS",
        }[energy.process_id]
    elif energy.stage == "WU":
        if energy.process_id.startswith("WU_1_"):
            emission_formula = "WU_AGRICULTURE_EMISSIONS"
        elif energy.process_id == "WU_2_18":
            emission_formula = "WU_POWER_COOLING_EMISSIONS"
        elif energy.process_id.startswith("WU_2_"):
            emission_formula = "WU_PROCESS_COOLING_EMISSIONS" if energy.component == "process_cooling" else "WU_BOILER_CARRIER_EMISSIONS"
        elif energy.process_id.startswith("WU_3_"):
            emission_formula = "WU_RESIDENTIAL_APPLIANCE_EMISSIONS" if energy.process_id in {"WU_3_2", "WU_3_3", "WU_3_8", "WU_3_9"} else "WU_RESIDENTIAL_HOT_WATER_EMISSIONS"
        else:
            emission_formula = "WU_SERVICE_HOT_WATER_EMISSIONS" if energy.process_id.startswith("WU_4_") else energy.formula_id
    elif energy.stage == "WCT":
        emission_formula = "WCT_COLLECTION_ELECTRIC_EMISSIONS" if energy.process_id == "WCT_1" else "WCT_TREATMENT_ELECTRIC_EMISSIONS"
    else:
        raise DataContractError(f"Unknown stage for indirect emissions: {energy.stage}")
    return EmissionResult(
        emission_id=emission_id,
        activity_id=energy.activity_id,
        energy_id=energy.energy_id,
        stage=energy.stage,
        sector=energy.sector,
        process_id=energy.process_id,
        province=energy.province,
        year=energy.year,
        component=f"{energy.component}_energy_indirect",
        scope="indirect_energy",
        gas="CO2e",
        carrier=energy.carrier,
        emissions_kg_co2e=value,
        emissions_mt_co2e=kg_co2e_to_mt(value),
        formula_id=emission_formula,
        parameter_ids="|".join(filter(None, [energy.parameter_ids, factor.parameter_id])),
        notes="Regional grid factor for electricity; carrier-specific factor for non-electric energy.",
    )
