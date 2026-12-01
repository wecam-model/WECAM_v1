from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from ..data.models import Activity, EmissionResult, EnergyResult
from ..exceptions import DataContractError
from ..data_io.normalized import NormalizedStore
from ..units import kg_co2e_to_mt, require_finite_nonnegative
from .common import energy_from_intensity, stable_id


@dataclass(frozen=True)
class MethaneTerms:
    """Shared Eq. 60 inputs used by deterministic and uncertainty execution."""

    population: float
    population_parameter_id: str
    tow_plant_kg: float
    sludge_bod_kg: float
    emission_factor: float
    parameter_ids: tuple[str, ...]


def methane_terms(
    activity: Activity,
    store: NormalizedStore,
    constants: Mapping[str, float],
    constant_ids: Mapping[str, str],
) -> MethaneTerms:
    if activity.process_id != "WCT_2" or activity.water_m3 is None:
        raise DataContractError(f"Methane terms require WCT_2 activity water: {activity.activity_id}")
    population = store.one_parameter("urban_population", "WCT_2", activity.province, activity.year)
    bod = store.one_parameter("bod_per_capita_adjusted", "WCT_2", activity.province, activity.year)
    factor = store.one_parameter("ch4_emission_factor", "WCT_2", activity.province, activity.year)
    if population.unit != "person":
        raise DataContractError(f"Urban population must use person, got {population.unit}")
    water = require_finite_nonnegative(activity.water_m3, f"{activity.activity_id}/water_m3")
    population_value = float(population.value)
    tow_total = population_value * float(bod.value) * 0.001 * 365.0
    tow_plant = tow_total * float(constants["plant_treatment_fraction"])
    sludge_bod = (
        water
        * float(constants["sludge_mass_kg_per_m3"])
        * float(constants["sludge_bod_equivalent_factor"])
    )
    # Both coefficients use dry sludge: m3 * kg dry sludge/m3 *
    # kg BOD/kg dry sludge = kg BOD, directly comparable to TOW_plant.
    return MethaneTerms(
        population=population_value,
        population_parameter_id=population.parameter_id,
        tow_plant_kg=tow_plant,
        sludge_bod_kg=sludge_bod,
        emission_factor=float(factor.value),
        parameter_ids=(
            population.parameter_id,
            bod.parameter_id,
            factor.parameter_id,
            constant_ids["plant_treatment_fraction"],
            constant_ids["sludge_mass_kg_per_m3"],
            constant_ids["sludge_bod_equivalent_factor"],
            constant_ids["gwp_ch4"],
        ),
    )


def _direct_result(
    activity: Activity,
    *,
    component: str,
    gas: str,
    value_kg_co2e: float,
    formula_id: str,
    parameter_ids: Iterable[str],
    notes: str = "",
) -> EmissionResult:
    # Preserve the exact equation result. The run validator blocks negative values;
    # clipping here would hide an input/formula incompatibility.
    return EmissionResult(
        emission_id=stable_id("EMI", activity.activity_id, component, formula_id),
        activity_id=activity.activity_id,
        energy_id="",
        stage=activity.stage,
        sector=activity.sector,
        process_id=activity.process_id,
        province=activity.province,
        year=activity.year,
        component=component,
        scope="direct_process" if component != "treatment_chemicals" else "indirect_material",
        gas=gas,
        carrier="",
        emissions_kg_co2e=value_kg_co2e,
        emissions_mt_co2e=kg_co2e_to_mt(value_kg_co2e),
        formula_id=formula_id,
        parameter_ids="|".join(sorted(set(parameter_ids))),
        notes=notes,
    )


def calculate_energy(activity: Activity, store: NormalizedStore) -> list[EnergyResult]:
    if activity.stage != "WCT":
        raise DataContractError(f"WCT calculator received {activity.stage}")
    if activity.water_m3 is None:
        raise DataContractError(f"Missing WCT activity water: {activity.activity_id}")
    parameter = store.one_parameter(
        "energy_intensity", activity.process_id, activity.province, activity.year, carrier="ELC"
    )
    return [
        energy_from_intensity(
            activity,
            activity.water_m3,
            parameter,
            component="wastewater_collection" if activity.process_id == "WCT_1" else "wastewater_treatment",
            formula_id="WCT_COLLECTION_ENERGY" if activity.process_id == "WCT_1" else "WCT_TREATMENT_ENERGY",
        )
    ]


def calculate_direct(
    activity: Activity,
    store: NormalizedStore,
    constants: Mapping[str, float],
    constant_ids: Mapping[str, str],
) -> list[EmissionResult]:
    if activity.water_m3 is None:
        raise DataContractError(f"Missing WCT activity water: {activity.activity_id}")
    water = require_finite_nonnegative(activity.water_m3, f"{activity.activity_id}/water_m3")
    if activity.process_id == "WCT_1":
        factor = store.one_parameter(
            "collection_direct_emission_factor", "WCT_1", activity.province, activity.year
        )
        if factor.unit != "kg CO2e/m3":
            raise DataContractError(f"Collection factor has unit {factor.unit}")
        return [
            _direct_result(
                activity,
                component="collection_direct",
                gas="CO2e",
                value_kg_co2e=water * float(factor.value),
                formula_id="WCT_COLLECTION_DIRECT_EMISSIONS",
                parameter_ids=[factor.parameter_id],
            )
        ]
    if activity.process_id != "WCT_2":
        raise DataContractError(f"Unsupported WCT process: {activity.process_id}")

    methane = methane_terms(activity, store, constants, constant_ids)
    protein = store.one_parameter("protein_consumption_adjusted", "WCT_2", activity.province, activity.year)
    n2o_factor = store.one_parameter("n2o_emission_factor", "WCT_2", activity.province, activity.year)
    fossil_factor = store.one_parameter("fossil_co2_emission_factor", "WCT_2", activity.province, activity.year)
    chemical_factor = store.one_parameter("chemical_emission_factor", "WCT_2", activity.province, activity.year)
    if n2o_factor.unit != "kg N2O/kg N":
        raise DataContractError(f"N2O factor must use kg N2O/kg N, got {n2o_factor.unit}")

    # Eq. 60 applies the researcher-confirmed physical lower bound to the
    # degradable organic load. Small inconsistencies between TOW_plant and
    # S_oc must not create negative methane emissions.
    degradable_bod_kg = max(methane.tow_plant_kg - methane.sludge_bod_kg, 0.0)
    ch4_kg_co2e = degradable_bod_kg * methane.emission_factor * float(constants["gwp_ch4"])

    tn_total = (
        methane.population
        * float(protein.value)
        * 365.0
        / 1000.0
        * float(constants["protein_nitrogen_fraction"])
        * float(constants["non_consumption_factor"])
        * float(constants["household_nitrogen_factor"])
        * float(constants["industrial_commercial_nitrogen_factor"])
    )
    tn_plant = tn_total * float(constants["plant_treatment_fraction"])
    n2o_kg_co2e = tn_plant * float(n2o_factor.value) * float(constants["gwp_n2o"])
    fossil_kg_co2e = water * float(fossil_factor.value)
    chemical_kg_co2e = water * float(chemical_factor.value)
    return [
        _direct_result(
            activity,
            component="treatment_ch4",
            gas="CH4",
            value_kg_co2e=ch4_kg_co2e,
            formula_id="WCT_TREATMENT_CH4_EMISSIONS",
            parameter_ids=methane.parameter_ids,
            notes=(
                "AR5 GWP100 CH4=28; Eq. 60 uses max(TOW_plant-S_oc, 0) before "
                "applying the CH4 factor."
            ),
        ),
        _direct_result(
            activity,
            component="treatment_n2o",
            gas="N2O",
            value_kg_co2e=n2o_kg_co2e,
            formula_id="WCT_TREATMENT_N2O_EMISSIONS",
            parameter_ids=[
                methane.population_parameter_id,
                protein.parameter_id,
                n2o_factor.parameter_id,
                constant_ids["plant_treatment_fraction"],
                constant_ids["protein_nitrogen_fraction"],
                constant_ids["non_consumption_factor"],
                constant_ids["household_nitrogen_factor"],
                constant_ids["industrial_commercial_nitrogen_factor"],
                constant_ids["gwp_n2o"],
            ],
            notes="EF is kg N2O/kg N; no 44/28 conversion is applied.",
        ),
        _direct_result(
            activity,
            component="treatment_fossil_co2",
            gas="CO2",
            value_kg_co2e=fossil_kg_co2e,
            formula_id="WCT_TREATMENT_FOSSIL_CO2_EMISSIONS",
            parameter_ids=[fossil_factor.parameter_id],
        ),
        _direct_result(
            activity,
            component="treatment_chemicals",
            gas="CO2e",
            value_kg_co2e=chemical_kg_co2e,
            formula_id="WCT_TREATMENT_CHEMICAL_EMISSIONS",
            parameter_ids=[chemical_factor.parameter_id],
            notes="Included for WCT only; WTD treatment-chemical emissions remain excluded.",
        ),
    ]
