from __future__ import annotations

from ..data.models import Activity, EnergyResult
from ..exceptions import DataContractError
from ..data_io.normalized import NormalizedStore
from .common import energy_from_intensity


FORMULAS = {
    "WTD_1": "WTD_CONVENTIONAL_ENERGY",
    "WTD_2": "WTD_RECYCLED_ENERGY",
    "WTD_4": "WTD_RAINWATER_ENERGY",
    "WTD_5": "WTD_DISTRIBUTION_ENERGY",
}


def calculate(activity: Activity, store: NormalizedStore) -> list[EnergyResult]:
    if activity.stage != "WTD":
        raise DataContractError(f"WTD calculator received {activity.stage}")
    if activity.water_m3 is None:
        raise DataContractError(f"Missing WTD activity water: {activity.activity_id}")
    water = activity.water_m3
    if activity.process_id == "WTD_3":
        parameters = store.parameters_for("energy_intensity", "WTD_3", activity.province, activity.year)
        parameters = [row for row in parameters if row.carrier in {"ELC", "COA"}]
        if water > 0 and {row.carrier for row in parameters} != {"ELC", "COA"}:
            raise DataContractError(
                f"Positive WTD_3 activity requires ELC and COA intensities: {activity.activity_id}"
            )
        results = []
        for parameter in parameters:
            formula = "WTD_DESALINATION_ELECTRIC_ENERGY" if parameter.carrier == "ELC" else "WTD_DESALINATION_THERMAL_ENERGY"
            results.append(
                energy_from_intensity(
                    activity,
                    water,
                    parameter,
                    component="desalination_electricity" if parameter.carrier == "ELC" else "desalination_thermal",
                    formula_id=formula,
                    notes="Both carrier intensities use the same full activity water; they are not shares.",
                )
            )
        return results
    if activity.process_id not in FORMULAS:
        raise DataContractError(f"Unsupported WTD process: {activity.process_id}")
    parameter = store.one_parameter(
        "energy_intensity",
        activity.process_id,
        activity.province,
        activity.year,
        carrier="ELC",
        required=water > 0,
    )
    if parameter is None:
        return []
    return [
        energy_from_intensity(
            activity,
            water,
            parameter,
            component="process_energy",
            formula_id=FORMULAS[activity.process_id],
        )
    ]

