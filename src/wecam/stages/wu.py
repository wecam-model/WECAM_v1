from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from ..data.models import Activity, EnergyResult, Parameter
from ..exceptions import DataContractError
from ..data_io.normalized import NormalizedStore
from ..units import KWH_TO_GJ, gj_to_kwh, require_finite_nonnegative
from .common import energy_from_intensity, energy_record


@dataclass(frozen=True)
class ServiceBaseTerm:
    """One end-use contribution to service-sector energy before carrier allocation."""

    component: str
    energy_kwh_equivalent: float
    parameter_ids: tuple[str, ...]


def manufacturing_technology_response(archetype: str, parameters: Mapping[str, float]):
    """Separate signed industrial intervention result; MF02 inventory is unchanged.

    This interface is called by the manufacturing scenario builder, never by
    the historical attribution calculation or its nonnegative EnergyResult.
    """
    from wecam.manufacturing.core import evaluate_unit
    return evaluate_unit(archetype, parameters)


def _component_water(activity: Activity, store: NormalizedStore, name: str) -> float:
    component = store.components(activity).get(name)
    if component is None or component.water_m3 is None:
        raise DataContractError(f"Missing component {name}: {activity.activity_id}")
    return require_finite_nonnegative(component.water_m3, f"{activity.activity_id}/{name}")


def boiler_direct_energy_gj(
    *,
    water_process_steam_m3: float,
    steam_enthalpy_kj_kg: float,
    reference_enthalpy_kj_kg: float,
    boiler_efficiency: float,
    water_density_kg_m3: float,
) -> float:
    """Supply energy attributed to direct process steam, excluding system losses.

    Only the direct steam enthalpy increment is included. Boiler conversion
    efficiency is retained; this is not the complete boiler-system fuel demand.
    """
    for name, value in {
        "water_process_steam_m3": water_process_steam_m3,
        "water_density_kg_m3": water_density_kg_m3,
    }.items():
        require_finite_nonnegative(value, name)
    require_finite_nonnegative(water_density_kg_m3, "water_density_kg_m3", allow_zero=False)
    boiler_efficiency = require_finite_nonnegative(boiler_efficiency, "boiler_efficiency", allow_zero=False)
    if boiler_efficiency > 1.0:
        raise DataContractError("Boiler efficiency must be within (0, 1]")
    if not all(math.isfinite(value) for value in (steam_enthalpy_kj_kg, reference_enthalpy_kj_kg)):
        raise DataContractError("Steam and reference enthalpies must be finite")
    if steam_enthalpy_kj_kg < reference_enthalpy_kj_kg:
        raise DataContractError("Steam enthalpy must not be below reference enthalpy")
    direct = (
        water_density_kg_m3 * water_process_steam_m3
        * (steam_enthalpy_kj_kg - reference_enthalpy_kj_kg)
        / (1_000_000.0 * boiler_efficiency)
    )
    return require_finite_nonnegative(direct, "direct_process_steam_energy_gj")


def manufacturing_water_components(
    activity: Activity,
    store: NormalizedStore,
    constants: Mapping[str, float],
) -> tuple[dict[str, float], Parameter]:
    """Validate registered water bookkeeping before calculating direct steam.

    P_psteam has total boiler water as its denominator. Excluded water terms
    are retained for mass accounting, not used as energy residuals.
    """
    names = ["w_boiler", "w_steam", "w_blowdown", "w_sl", "w_psteam", "w_isteam", "w_cooling"]
    water = {name: _component_water(activity, store, name) for name in names}
    share = store.one_parameter("process_steam_share", activity.process_id, activity.province, activity.year)
    if share.unit != "1" or share.value is None or not 0.0 <= share.value <= 1.0:
        raise DataContractError(f"Process steam share requires unit 1 and value within [0, 1]: {activity.activity_id}")
    loss_fraction = constants["boiler_water_loss_fraction"]
    if not math.isfinite(loss_fraction) or not 0.0 <= loss_fraction <= 1.0:
        raise DataContractError("Boiler water loss fraction must be within [0, 1]")
    boiler = water["w_boiler"]
    process = boiler * share.value
    loss = boiler * loss_fraction
    indirect = boiler - water["w_blowdown"] - loss - process
    tolerance = max(1e-6, boiler * 1e-12)
    if indirect < -tolerance:
        raise DataContractError(f"Boiler water fractions exceed total water: {activity.activity_id}")
    expected = {
        "w_steam": boiler - water["w_blowdown"],
        "w_psteam": process,
        "w_sl": loss,
        "w_isteam": max(indirect, 0.0),
    }
    for name, value in expected.items():
        if not math.isclose(water[name], value, rel_tol=1e-12, abs_tol=1e-6):
            raise DataContractError(
                f"Inconsistent manufacturing water {activity.activity_id}/{name}: "
                f"input={water[name]:.12g}, expected={value:.12g}; rebuild derived components"
            )
    water.update(expected)
    return water, share


def _calculate_agriculture(activity: Activity, store: NormalizedStore) -> list[EnergyResult]:
    if activity.water_m3 is None:
        raise DataContractError(f"Missing agricultural activity water: {activity.activity_id}")
    parameter = store.one_parameter(
        "energy_intensity", activity.process_id, activity.province, activity.year, carrier="ELC"
    )
    return [
        energy_from_intensity(
            activity,
            activity.water_m3,
            parameter,
            component="irrigation",
            formula_id="WU_AGRICULTURE_ENERGY",
            notes="WU_1_4/WU_1_5 retain activity water and use exact structural-zero intensity.",
        )
    ]


def _calculate_manufacturing(
    activity: Activity,
    store: NormalizedStore,
    constants: Mapping[str, float],
    constant_ids: Mapping[str, str],
) -> list[EnergyResult]:
    water, process_share = manufacturing_water_components(activity, store, constants)
    parameters = {
        name: store.one_parameter(name, activity.process_id, activity.province, activity.year)
        for name in ["steam_enthalpy", "reference_enthalpy", "boiler_efficiency"]
    }
    direct = boiler_direct_energy_gj(
        water_process_steam_m3=water["w_psteam"],
        steam_enthalpy_kj_kg=float(parameters["steam_enthalpy"].value),
        reference_enthalpy_kj_kg=float(parameters["reference_enthalpy"].value),
        boiler_efficiency=float(parameters["boiler_efficiency"].value),
        water_density_kg_m3=float(constants["water_density_kg_m3"]),
    )
    shares = store.shares(activity.process_id, "all", province=activity.province, year=activity.year)
    if abs(sum(row.share for row in shares) - 1.0) > 1e-9:
        raise DataContractError(f"Manufacturing energy shares do not sum to one: {activity.process_id}")
    parameter_ids = [
        *(row.parameter_id for row in parameters.values()),
        constant_ids["water_density_kg_m3"],
        process_share.parameter_id,
    ]
    results: list[EnergyResult] = []
    for share in shares:
        allocated_gj = direct * share.share
        unit = "kWh" if share.carrier == "ELC" else "GJ"
        value = gj_to_kwh(allocated_gj) if share.carrier == "ELC" else allocated_gj
        results.append(
            energy_record(
                activity,
                component="direct_boiler_steam",
                carrier=share.carrier,
                value=value,
                unit=unit,
                formula_id="WU_BOILER_DIRECT_STEAM_ENERGY",
                parameter_ids=[*parameter_ids, share.share_id],
                notes=(
                    "Direct process steam only: W_psteam=W_boiler*P_psteam; "
                    "rho*W_psteam*(H_steam-H0)/(1e6*eta). Boiler efficiency retained; "
                    "indirect steam, blowdown, steam leakage and separate system-loss energy excluded."
                ),
            )
        )
    cooling_ei = store.one_parameter(
        "industrial_cooling_energy_intensity", activity.process_id, activity.province, activity.year
    )
    results.append(
        energy_from_intensity(
            activity,
            water["w_cooling"],
            cooling_ei,
            component="process_cooling",
            formula_id="WU_PROCESS_COOLING_ENERGY",
            notes="Electric cooling is calculated in kWh; unified GJ uses × 0.0036.",
        )
    )
    return results


def _calculate_power_cooling(
    activity: Activity,
    store: NormalizedStore,
    constants: Mapping[str, float],
    constant_ids: Mapping[str, str],
) -> list[EnergyResult]:
    water = _component_water(activity, store, "w_power_cooling")
    intensity = store.one_parameter(
        "industrial_cooling_energy_intensity", activity.process_id, activity.province, activity.year
    )
    if water == 0:
        return [
            energy_from_intensity(
                activity,
                water,
                intensity,
                component="power_generation_cooling",
                formula_id="WU_POWER_COOLING_ENERGY",
                notes="Zero cooling activity yields exact zero energy; unavailable cooling shares are not imputed.",
            )
        ]
    recirculating = store.one_parameter(
        "cooling_water_share", activity.process_id, activity.province, activity.year,
        component="r_recirculating_cooling",
    )
    once_through = store.one_parameter(
        "cooling_water_share", activity.process_id, activity.province, activity.year,
        component="r_once_through",
    )
    share_sum = float(recirculating.value) + float(once_through.value)
    if abs(share_sum - 1.0) > 1e-9:
        raise DataContractError(f"Power-cooling water shares do not sum to one: {activity.activity_id}")
    if intensity.unit != "kWh/m3" or intensity.carrier != "ELC" or intensity.value is None:
        raise DataContractError(f"Invalid recirculating cooling intensity: {intensity.parameter_id}")
    recirculating_kwh = water * float(recirculating.value) * float(intensity.value)
    once_through_kwh = water * float(once_through.value) * constants["once_through_cooling_intensity"]
    return [
        energy_record(
            activity,
            component="power_generation_cooling",
            carrier="ELC",
            value=recirculating_kwh + once_through_kwh,
            unit="kWh",
            formula_id="WU_POWER_COOLING_ENERGY",
            parameter_ids=[
                intensity.parameter_id,
                recirculating.parameter_id,
                once_through.parameter_id,
                constant_ids["once_through_cooling_intensity"],
            ],
            notes="Recirculating make-up and once-through withdrawal use separate cooling electricity intensities.",
        )
    ]


def _calculate_residential(activity: Activity, store: NormalizedStore) -> list[EnergyResult]:
    components = store.components(activity)
    results: list[EnergyResult] = []
    for group in ("urban", "rural"):
        component = components.get(group)
        if component is None or component.water_m3 is None:
            raise DataContractError(f"Missing residential {group} water: {activity.activity_id}")
        shares = store.shares(activity.process_id, group, province=activity.province, year=activity.year)
        if not shares:
            intensity = store.one_parameter(
                "energy_intensity", activity.process_id, activity.province, activity.year, carrier="ELC"
            )
            if float(intensity.value) != 0.0:
                raise DataContractError(f"Missing residential shares for non-zero process: {activity.process_id}")
            results.append(
                energy_from_intensity(
                    activity,
                    component.water_m3,
                    intensity,
                    component=f"{group}_end_use",
                    formula_id="WU_RESIDENTIAL_APPLIANCE_ENERGY",
                    notes="Zero-energy residential end use; no carrier allocation required.",
                )
            )
            continue
        if abs(sum(row.share for row in shares) - 1.0) > 1e-9:
            raise DataContractError(f"Residential shares do not sum to one: {activity.process_id}/{group}")
        for share in shares:
            intensity = store.one_parameter(
                "energy_intensity", activity.process_id, activity.province, activity.year, carrier=share.carrier
            )
            results.append(
                energy_from_intensity(
                    activity,
                    component.water_m3,
                    intensity,
                    component=f"{group}_end_use",
                    formula_id="WU_RESIDENTIAL_HOT_WATER_ENERGY" if activity.process_id not in {"WU_3_2", "WU_3_3", "WU_3_9"} else "WU_RESIDENTIAL_APPLIANCE_ENERGY",
                    multiplier=share.share,
                    extra_parameter_ids=[share.share_id],
                    notes="Unique population-group water is referenced by carrier energy allocation; no carrier-specific water records are created.",
                )
            )
    return results


def service_base_terms(
    activity: Activity,
    store: NormalizedStore,
    constants: Mapping[str, float],
    constant_ids: Mapping[str, str],
) -> list[ServiceBaseTerm]:
    components = store.components(activity)
    terms: list[ServiceBaseTerm] = []
    for name in ("shower", "faucet", "kitchen", "clothes_washer", "other"):
        component = components.get(name)
        if component is None or component.water_m3 is None:
            raise DataContractError(f"Missing service component {name}: {activity.activity_id}")
        intensity = store.one_parameter(
            "end_use_energy_intensity",
            activity.process_id,
            activity.province,
            activity.year,
            carrier="ELC",
            component=name,
        )
        factor = float(constants["kitchen_factor"]) if name == "kitchen" else 1.0
        parameter_ids = [intensity.parameter_id]
        if name == "kitchen":
            parameter_ids.append(constant_ids["kitchen_factor"])
        terms.append(
            ServiceBaseTerm(
                component=name,
                energy_kwh_equivalent=component.water_m3 * float(intensity.value) * factor,
                parameter_ids=tuple(parameter_ids),
            )
        )
    return terms


def _calculate_service(
    activity: Activity,
    store: NormalizedStore,
    constants: Mapping[str, float],
    constant_ids: Mapping[str, str],
) -> list[EnergyResult]:
    terms = service_base_terms(activity, store, constants, constant_ids)
    base_kwh = sum(row.energy_kwh_equivalent for row in terms)
    parameter_ids = [parameter_id for row in terms for parameter_id in row.parameter_ids]
    shares = store.shares(activity.process_id, "all", province=activity.province, year=activity.year)
    if abs(sum(row.share for row in shares) - 1.0) > 1e-9:
        raise DataContractError(f"Service shares do not sum to one: {activity.process_id}")
    results = []
    for share in shares:
        allocated_kwh_equivalent = base_kwh * share.share
        unit = "kWh" if share.carrier == "ELC" else "GJ"
        value = allocated_kwh_equivalent if share.carrier == "ELC" else allocated_kwh_equivalent * KWH_TO_GJ
        results.append(
            energy_record(
                activity,
                component="service_end_uses",
                carrier=share.carrier,
                value=value,
                unit=unit,
                formula_id="WU_SERVICE_END_USE_ENERGY",
                parameter_ids=[*parameter_ids, share.share_id],
                notes="Total end-use energy is calculated once and then allocated by carrier structure.",
            )
        )
    return results


def calculate(
    activity: Activity,
    store: NormalizedStore,
    constants: Mapping[str, float],
    constant_ids: Mapping[str, str],
) -> list[EnergyResult]:
    if activity.stage != "WU":
        raise DataContractError(f"WU calculator received {activity.stage}")
    process = activity.process_id
    if process.startswith("WU_1_"):
        return _calculate_agriculture(activity, store)
    if process == "WU_2_18":
        return _calculate_power_cooling(activity, store, constants, constant_ids)
    if process.startswith("WU_2_"):
        return _calculate_manufacturing(activity, store, constants, constant_ids)
    if process.startswith("WU_3_"):
        return _calculate_residential(activity, store)
    if process.startswith("WU_4_"):
        return _calculate_service(activity, store, constants, constant_ids)
    raise DataContractError(f"Unsupported WU process: {process}")
