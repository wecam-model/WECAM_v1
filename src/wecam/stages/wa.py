from __future__ import annotations

from ..data.models import Activity, EnergyResult
from ..exceptions import DataContractError
from ..data_io.normalized import NormalizedStore
from .common import energy_from_intensity


FORMULAS = {
    "WA_1_1": "WA_STORAGE_ENERGY",
    "WA_1_3": "WA_LIFTING_ENERGY",
    "WA_3": "WA_TRANSFER_ENERGY",
}


def calculate(activity: Activity, store: NormalizedStore) -> list[EnergyResult]:
    if activity.stage != "WA":
        raise DataContractError(f"WA calculator received {activity.stage}")
    if activity.process_id == "WA_1_2":
        return []
    water = activity.water_m3
    if water is None:
        raise DataContractError(f"Missing WA activity water: {activity.activity_id}")
    if activity.process_id == "WA_2":
        shares = store.shares("WA_2", "all", province=activity.province, year=activity.year)
        if abs(sum(row.share for row in shares) - 1.0) > 1e-9:
            raise DataContractError("WA_2 energy allocation shares must sum to one")
        results = []
        for share in shares:
            parameter = store.one_parameter(
                "energy_intensity", "WA_2", activity.province, activity.year, carrier=share.carrier
            )
            formula = "WA_GROUNDWATER_ELECTRIC_ENERGY" if share.carrier == "ELC" else "WA_GROUNDWATER_OIL_ENERGY"
            results.append(
                energy_from_intensity(
                    activity,
                    water,
                    parameter,
                    component="groundwater_extraction",
                    formula_id=formula,
                    multiplier=share.share,
                    extra_parameter_ids=[share.share_id],
                    notes="One activity-water record referenced by a carrier allocation; water is not duplicated.",
                )
            )
        return results
    if activity.process_id not in FORMULAS:
        raise DataContractError(f"Unsupported WA process: {activity.process_id}")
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
