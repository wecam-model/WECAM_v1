from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from ..exceptions import DataContractError
from ..config import AppConfig
from ..execution.deterministic import build_deterministic_state
from ..stages import wct, wu


Signature = tuple[tuple[str, ...], tuple[str, ...]]


@dataclass(frozen=True)
class Term:
    base_value: float
    process_index: int
    signature: Signature
    stage: str
    year: int
    carrier: str
    scope: str
    component: str
    gas: str


@dataclass
class SparseSignatureBasis:
    dimension: int
    signatures: list[Signature]
    indices: list[np.ndarray]
    values: list[np.ndarray]

    @classmethod
    def build(
        cls,
        terms: Iterable[Term],
        dimension: int,
        dimension_index,
    ) -> "SparseSignatureBasis":
        buckets: dict[Signature, dict[int, float]] = defaultdict(lambda: defaultdict(float))
        for term in terms:
            if term.base_value == 0.0:
                continue
            index = int(dimension_index(term))
            buckets[term.signature][index] += float(term.base_value)
        signatures = sorted(buckets, key=lambda row: (row[0], row[1]))
        indices: list[np.ndarray] = []
        values: list[np.ndarray] = []
        for signature in signatures:
            pairs = sorted(buckets[signature].items())
            indices.append(np.fromiter((row[0] for row in pairs), dtype=np.int64))
            values.append(np.fromiter((row[1] for row in pairs), dtype=np.float64))
        return cls(dimension=dimension, signatures=signatures, indices=indices, values=values)

    def evaluate(self, factors: np.ndarray, factor_index: dict[str, int]) -> np.ndarray:
        result = np.zeros((factors.shape[0], self.dimension), dtype=np.float64)
        for signature, indices, values in zip(self.signatures, self.indices, self.values, strict=True):
            numerators, denominators = signature
            multiplier = np.ones(factors.shape[0], dtype=np.float64)
            for uncertainty_id in numerators:
                multiplier *= factors[:, factor_index[uncertainty_id]]
            for uncertainty_id in denominators:
                multiplier /= factors[:, factor_index[uncertainty_id]]
            result[:, indices] += multiplier[:, None] * values[None, :]
        return result


@dataclass(frozen=True)
class Reducer:
    keys: list[tuple]
    order: np.ndarray
    starts: np.ndarray

    def reduce(self, values: np.ndarray) -> np.ndarray:
        return np.add.reduceat(values[:, self.order], self.starts, axis=1)


def _make_reducer(labels: list[tuple], key_order) -> Reducer:
    keys = sorted(set(labels), key=key_order)
    key_index = {key: index for index, key in enumerate(keys)}
    groups = np.fromiter((key_index[key] for key in labels), dtype=np.int64)
    order = np.argsort(groups, kind="stable")
    ordered_groups = groups[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ordered_groups)) + 1]
    if len(starts) != len(keys):
        raise DataContractError("Reducer key coverage mismatch")
    return Reducer(keys=keys, order=order, starts=starts)


def _signature(numerators: Iterable[str] = (), denominators: Iterable[str] = ()) -> Signature:
    return tuple(sorted(numerators)), tuple(sorted(denominators))


def _carbon_factor(carrier: str) -> str:
    mapping = {
        "ELC": "EF_ELC",
        "COA": "EF_COA",
        "GAS": "EF_GAS",
        "OIL": "EF_OIL",
        "BIO": "EF_BIO",
        "SOL": "EF_SOL",
    }
    if carrier not in mapping:
        raise DataContractError(f"No uncertainty factor for carrier: {carrier}")
    return mapping[carrier]


def _energy_signature(
    stage: str, sector: str, component: str, *, split_power_cooling: bool = False
) -> Signature:
    if stage == "WA":
        return _signature(["WA_WATER", "WA_EI"])
    if stage == "WTD":
        return _signature(["WTD_WATER", "WTD_EI"])
    if stage == "WCT":
        return _signature(["WCT_WATER", "WCT_EI"])
    if stage != "WU":
        raise DataContractError(f"Unsupported energy Stage: {stage}")
    if sector == "agriculture":
        return _signature(["WU_AGR_WATER", "WU_AGR_EI"])
    if sector == "industrial":
        if component == "direct_boiler_steam":
            # Base value comes from the direct-only shared kernel. Process
            # steam share stays fixed; no excluded loss-energy term is added.
            return _signature(["WU_IND_STEAM_WATER"], ["WU_IND_BOILER_EFF"])
        if component in {"process_cooling", "power_generation_cooling"}:
            intensity = "WU_IND_COOL_EI"
            if component == "power_generation_cooling" and split_power_cooling:
                # The deterministic term already adds both cooling technologies,
                # with each intensity applied to its own water-volume basis.
                intensity = "POWER_ENDUSE_EI"
            return _signature(["WU_IND_COOL_WATER", intensity])
    if sector == "residential":
        if component == "urban_end_use":
            return _signature(["WU_RES_URBAN_WATER", "WU_RES_EI"])
        if component == "rural_end_use":
            return _signature(["WU_RES_RURAL_WATER", "WU_RES_EI"])
    raise DataContractError(f"Unsupported energy uncertainty mapping: {stage}/{sector}/{component}")


SERVICE_FACTORS = {
    "shower": ("WU_SER_SHOWER_WATER", "WU_SER_SHOWER_EI"),
    "faucet": ("WU_SER_FAUCET_WATER", "WU_SER_FAUCET_EI"),
    "kitchen": ("WU_SER_KITCHEN_WATER", "WU_SER_KITCHEN_EI"),
    "clothes_washer": ("WU_SER_CLOTHES_WATER", "WU_SER_CLOTHES_EI"),
    "other": ("WU_SER_OTHER_WATER", "WU_SER_OTHER_EI"),
}
SHARED_SERVICE_FACTORS = ("WU_SER_WATER", "WU_SER_EI")


@dataclass
class CompiledModel:
    process_rows: list[dict[str, object]]
    province_reducer: Reducer
    national_reducer: Reducer
    carrier_keys: list[tuple[str, int, str]]
    component_keys: list[tuple[str, int, str, str, str]]
    energy_process_basis: SparseSignatureBasis
    emission_process_basis: SparseSignatureBasis
    energy_carrier_basis: SparseSignatureBasis
    emission_carrier_basis: SparseSignatureBasis
    emission_component_basis: SparseSignatureBasis
    ch4_process_indices: np.ndarray
    ch4_tow_kg: np.ndarray
    ch4_sludge_bod_kg: np.ndarray
    ch4_factor: np.ndarray
    ch4_component_indices: np.ndarray
    gwp_ch4: float
    deterministic_energy_gj: np.ndarray
    deterministic_emissions_kg: np.ndarray
    compile_diagnostics: dict[str, float | int]

    def evaluate(
        self,
        factors: np.ndarray,
        factor_index: dict[str, int],
        *,
        include_detail_groups: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        efficiency_factor = factors[:, factor_index["WU_IND_BOILER_EFF"]]
        if not np.all(np.isfinite(efficiency_factor)) or np.any(efficiency_factor <= 0):
            raise DataContractError("Boiler efficiency multiplier must be finite and positive")
        maximum = self.compile_diagnostics["boiler_efficiency_baseline_maximum"]
        if np.any(efficiency_factor * maximum > 1.0 + 1e-12):
            raise DataContractError("Sampled boiler efficiency exceeds 1; bind physical bounds before sampling")
        minimum = self.compile_diagnostics.get("boiler_efficiency_absolute_minimum")
        if minimum is not None and np.any(efficiency_factor * self.compile_diagnostics["boiler_efficiency_baseline_minimum"] < minimum - 1e-12):
            raise DataContractError("Sampled boiler efficiency is below the registered study minimum")
        energy = self.energy_process_basis.evaluate(factors, factor_index)
        emissions = self.emission_process_basis.evaluate(factors, factor_index)
        water_factor = factors[:, factor_index["WCT_WATER"]]
        ef_factor = factors[:, factor_index["WCT_EF_CH4"]]
        ch4 = np.maximum(
            self.ch4_tow_kg[None, :] - water_factor[:, None] * self.ch4_sludge_bod_kg[None, :],
            0.0,
        ) * self.ch4_factor[None, :] * ef_factor[:, None] * self.gwp_ch4
        emissions[:, self.ch4_process_indices] += ch4
        if not include_detail_groups:
            return energy, emissions, None, None, None
        energy_carrier = self.energy_carrier_basis.evaluate(factors, factor_index)
        emission_carrier = self.emission_carrier_basis.evaluate(factors, factor_index)
        emission_component = self.emission_component_basis.evaluate(factors, factor_index)
        for component_index in np.unique(self.ch4_component_indices):
            positions = np.flatnonzero(self.ch4_component_indices == component_index)
            emission_component[:, component_index] += ch4[:, positions].sum(axis=1)
        return energy, emissions, energy_carrier, emission_carrier, emission_component


def compile_model(
    config: AppConfig, *, shared_service_factors: bool = False, split_power_cooling: bool = False
) -> CompiledModel:
    """Compile vectorized uncertainty terms from the shared deterministic kernel."""

    state = build_deterministic_state(config)
    failures = [
        row for row in state.validations
        if row["severity"] == "P0" and row["status"] == "FAIL"
    ]
    if failures:
        raise DataContractError("Cannot compile uncertainty model from a failing deterministic state")
    process_rows = state.process_rows
    energy_rows = [row.as_row() for row in state.energy]
    emission_rows = [row.as_row() for row in state.emissions]
    process_index = {row["activity_id"]: index for index, row in enumerate(process_rows)}
    if len(process_index) != len(state.activities):
        raise DataContractError("Compiled process-key coverage differs from deterministic activity coverage")

    energy_terms: list[Term] = []
    emission_terms: list[Term] = []
    energy_signature_by_id: dict[str, Signature] = {}
    for row in energy_rows:
        if row["sector"] == "commercial_public_service":
            continue
        signature = _energy_signature(
            row["stage"], row["sector"], row["component"], split_power_cooling=split_power_cooling
        )
        energy_signature_by_id[row["energy_id"]] = signature
        energy_terms.append(
            Term(
                base_value=float(row["energy_gj"]),
                process_index=process_index[row["activity_id"]],
                signature=signature,
                stage=row["stage"],
                year=int(row["year"]),
                carrier=row["carrier"],
                scope="energy",
                component=row["component"],
                gas="",
            )
        )

    for row in emission_rows:
        if row["sector"] == "commercial_public_service":
            continue
        if row["scope"] == "indirect_energy":
            energy_signature = energy_signature_by_id[row["energy_id"]]
            signature = _signature([*energy_signature[0], _carbon_factor(row["carrier"])], energy_signature[1])
        elif row["component"] == "collection_direct":
            signature = _signature(["WCT_WATER", "WCT_EF_COLLECTION"])
        elif row["component"] == "treatment_n2o":
            signature = _signature(["WCT_EF_N2O"])
        elif row["component"] == "treatment_fossil_co2":
            signature = _signature(["WCT_WATER", "WCT_EF_FCO2"])
        elif row["component"] == "treatment_chemicals":
            signature = _signature(["WCT_WATER", "WCT_EF_CHEM"])
        elif row["component"] == "treatment_ch4":
            continue
        else:
            raise DataContractError(f"Unsupported direct-emission mapping: {row['component']}")
        emission_terms.append(
            Term(
                base_value=float(row["emissions_kg_co2e"]),
                process_index=process_index[row["activity_id"]],
                signature=signature,
                stage=row["stage"],
                year=int(row["year"]),
                carrier=row["carrier"],
                scope=row["scope"],
                component=row["component"],
                gas=row["gas"],
            )
        )

    store = state.store
    constants = state.constants
    constant_ids = state.constant_ids
    for activity in state.activities:
        if activity.sector != "commercial_public_service":
            continue
        shares = store.shares(activity.process_id, "all", province=activity.province, year=activity.year)
        if abs(sum(row.share for row in shares) - 1.0) > 1e-9:
            raise DataContractError(f"Service shares do not sum to one: {activity.process_id}")
        for base_term in wu.service_base_terms(activity, store, constants, constant_ids):
            component_name = base_term.component
            uncertainty_ids = SHARED_SERVICE_FACTORS if shared_service_factors else SERVICE_FACTORS[component_name]
            base_kwh = base_term.energy_kwh_equivalent
            signature = _signature(uncertainty_ids)
            for share in shares:
                base_energy_gj = base_kwh * share.share * 0.0036
                energy_term = Term(
                    base_value=base_energy_gj,
                    process_index=process_index[activity.activity_id],
                    signature=signature,
                    stage="WU",
                    year=activity.year,
                    carrier=share.carrier,
                    scope="energy",
                    component="service_end_uses",
                    gas="",
                )
                energy_terms.append(energy_term)
                if share.carrier == "ELC":
                    central_emission = base_kwh * share.share * float(store.grid_factor(activity.province, activity.year).value)
                else:
                    central_emission = base_energy_gj * float(store.fuel_factor(share.carrier).value)
                emission_terms.append(
                    Term(
                        base_value=central_emission,
                        process_index=energy_term.process_index,
                        signature=_signature([*signature[0], _carbon_factor(share.carrier)], signature[1]),
                        stage="WU",
                        year=activity.year,
                        carrier=share.carrier,
                        scope="indirect_energy",
                        component="service_end_uses_energy_indirect",
                        gas="CO2e",
                    )
                )

    stage_order = {"WA": 0, "WTD": 1, "WU": 2, "WCT": 3}
    province_labels = [(row["stage"], row["province"], int(row["year"])) for row in process_rows]
    province_reducer = _make_reducer(
        province_labels,
        lambda row: (stage_order[row[0]], row[1], row[2]),
    )
    province_to_national = [(stage, year) for stage, _province, year in province_reducer.keys]
    national_reducer = _make_reducer(
        province_to_national,
        lambda row: (stage_order[row[0]], row[1]),
    )

    carrier_keys = sorted(
        {(row.stage, row.year, row.carrier) for row in energy_terms},
        key=lambda row: (stage_order[row[0]], row[1], row[2]),
    )
    carrier_index = {key: index for index, key in enumerate(carrier_keys)}
    component_keys = sorted(
        {(row.stage, row.year, row.scope, row.component, row.gas) for row in emission_terms}
        | {
            ("WCT", year, "direct_process", "treatment_ch4", "CH4")
            for year in range(config.domain.start_year, config.domain.end_year + 1)
        },
        key=lambda row: (stage_order[row[0]], row[1], row[2], row[3], row[4]),
    )
    component_index = {key: index for index, key in enumerate(component_keys)}

    energy_process_basis = SparseSignatureBasis.build(energy_terms, len(process_rows), lambda row: row.process_index)
    emission_process_basis = SparseSignatureBasis.build(emission_terms, len(process_rows), lambda row: row.process_index)
    energy_carrier_basis = SparseSignatureBasis.build(
        energy_terms,
        len(carrier_keys),
        lambda row: carrier_index[(row.stage, row.year, row.carrier)],
    )
    indirect_terms = [row for row in emission_terms if row.scope == "indirect_energy"]
    emission_carrier_basis = SparseSignatureBasis.build(
        indirect_terms,
        len(carrier_keys),
        lambda row: carrier_index[(row.stage, row.year, row.carrier)],
    )
    emission_component_basis = SparseSignatureBasis.build(
        emission_terms,
        len(component_keys),
        lambda row: component_index[(row.stage, row.year, row.scope, row.component, row.gas)],
    )

    ch4_process_indices: list[int] = []
    ch4_tow: list[float] = []
    ch4_sludge_bod: list[float] = []
    ch4_factor: list[float] = []
    ch4_component_indices: list[int] = []
    for activity in state.activities:
        if activity.process_id != "WCT_2":
            continue
        methane = wct.methane_terms(activity, store, constants, constant_ids)
        ch4_process_indices.append(process_index[activity.activity_id])
        ch4_tow.append(methane.tow_plant_kg)
        ch4_sludge_bod.append(methane.sludge_bod_kg)
        ch4_factor.append(methane.emission_factor)
        ch4_component_indices.append(
            component_index[("WCT", activity.year, "direct_process", "treatment_ch4", "CH4")]
        )

    deterministic_energy = np.fromiter((float(row["energy_gj"]) for row in process_rows), dtype=np.float64)
    deterministic_emissions = np.fromiter(
        (float(row["total_emissions_kg_co2e"]) for row in process_rows), dtype=np.float64
    )
    compiled = CompiledModel(
        process_rows=process_rows,
        province_reducer=province_reducer,
        national_reducer=national_reducer,
        carrier_keys=carrier_keys,
        component_keys=component_keys,
        energy_process_basis=energy_process_basis,
        emission_process_basis=emission_process_basis,
        energy_carrier_basis=energy_carrier_basis,
        emission_carrier_basis=emission_carrier_basis,
        emission_component_basis=emission_component_basis,
        ch4_process_indices=np.asarray(ch4_process_indices, dtype=np.int64),
        ch4_tow_kg=np.asarray(ch4_tow, dtype=np.float64),
        ch4_sludge_bod_kg=np.asarray(ch4_sludge_bod, dtype=np.float64),
        ch4_factor=np.asarray(ch4_factor, dtype=np.float64),
        ch4_component_indices=np.asarray(ch4_component_indices, dtype=np.int64),
        gwp_ch4=float(constants["gwp_ch4"]),
        deterministic_energy_gj=deterministic_energy,
        deterministic_emissions_kg=deterministic_emissions,
        compile_diagnostics={
            "boiler_efficiency_baseline_minimum": min(
                float(state.store.one_parameter("boiler_efficiency", a.process_id, a.province, a.year).value)
                for a in state.activities if a.sector == "industrial" and a.process_id != "WU_2_18"
            ),
            "boiler_efficiency_baseline_maximum": max(
                float(state.store.one_parameter("boiler_efficiency", a.process_id, a.province, a.year).value)
                for a in state.activities if a.sector == "industrial" and a.process_id != "WU_2_18"
            ),
        },
    )
    factor_ids = {
        uncertainty_id
        for basis in (
            compiled.energy_process_basis,
            compiled.emission_process_basis,
            compiled.energy_carrier_basis,
            compiled.emission_carrier_basis,
            compiled.emission_component_basis,
        )
        for signature in basis.signatures
        for side in signature
        for uncertainty_id in side
    } | {"WCT_WATER", "WCT_EF_CH4"}
    dummy_index = {uncertainty_id: index for index, uncertainty_id in enumerate(sorted(factor_ids))}
    factors = np.ones((1, len(dummy_index)), dtype=np.float64)
    energy_zero, emissions_zero, *_ = compiled.evaluate(factors, dummy_index, include_detail_groups=False)
    energy_difference = float(np.max(np.abs(energy_zero[0] - deterministic_energy)))
    emission_difference = float(np.max(np.abs(emissions_zero[0] - deterministic_emissions)))
    compiled.compile_diagnostics = {
        **compiled.compile_diagnostics,
        "process_keys": len(process_rows),
        "province_stage_year_keys": len(province_reducer.keys),
        "national_stage_year_keys": len(national_reducer.keys),
        "carrier_keys": len(carrier_keys),
        "emission_component_keys": len(component_keys),
        "energy_signatures": len(energy_process_basis.signatures),
        "emission_signatures": len(emission_process_basis.signatures),
        "ch4_nonlinear_keys": len(ch4_process_indices),
        "required_uncertainty_ids": sorted(factor_ids),
        "zero_variance_max_abs_energy_gj": energy_difference,
        "zero_variance_max_abs_emissions_kg_co2e": emission_difference,
    }
    if energy_difference > 1e-6 or emission_difference > 0.01:
        raise DataContractError(
            f"Compiled zero-variance model does not reconcile: energy={energy_difference}, emissions={emission_difference}"
        )
    return compiled
