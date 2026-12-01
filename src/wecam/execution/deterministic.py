"""Deterministic four-Stage execution and traceable standard outputs."""

from __future__ import annotations

import csv
import json
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wecam import __version__
from wecam.config import AppConfig
from wecam.data.contracts import sha256_file, verify_data_package
from wecam.data.models import Activity, EmissionResult, EnergyResult
from wecam.exceptions import DataContractError, ValidationGateError
from wecam.data_io.files import write_json
from wecam.data_io.normalized import NormalizedStore
from wecam.parameters import load_boiler_efficiency_bounds, load_model_parameters
from wecam.reporting.csv_writer import write_rows
from wecam.stages import wa, wct, wtd, wu
from wecam.stages.common import indirect_emission
from wecam.validation.run_checks import validate_run

from wecam.run_context import make_run_id


ENERGY_COLUMNS = [
    "activity_id", "stage", "sector", "process_id", "province", "year",
    "component", "carrier", "energy_value", "unit", "energy_gj",
]
EMISSION_COLUMNS = [
    "activity_id", "stage", "sector", "process_id",
    "province", "year", "component", "scope", "gas", "carrier", "emissions_kg_co2e",
    "emissions_mt_co2e",
]


@dataclass(frozen=True)
class DeterministicState:
    """In-memory output of the shared four-Stage scientific kernel."""

    store: NormalizedStore
    constants: dict[str, float]
    constant_ids: dict[str, str]
    activities: list[Activity]
    energy: list[EnergyResult]
    emissions: list[EmissionResult]
    validations: list[dict[str, object]]
    process_rows: list[dict[str, object]]
    stage_rows: list[dict[str, object]]
    national_rows: list[dict[str, object]]
    period_rows: list[dict[str, object]]


def _read_vocab(path: Path, key: str, *, included_only: bool = False) -> set[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if included_only:
        rows = [row for row in rows if row.get("included", "").lower() == "true"]
    return {row[key] for row in rows}


def _read_region_set(schema_root: Path, region_set: str) -> set[str]:
    known_provinces = _read_vocab(
        schema_root / "provinces.csv", "province", included_only=True
    )
    registry = schema_root / "region_sets.csv"
    if not registry.is_file():
        raise DataContractError(f"Region-set registry not found: {registry}")
    with registry.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    selected = {
        row["province"]
        for row in rows
        if row.get("region_set") == region_set
        and row.get("included", "").lower() == "true"
    }
    if not selected:
        raise DataContractError(f"Unknown or empty region_set: {region_set}")
    unknown = selected - known_provinces
    if unknown:
        raise DataContractError(
            f"Region set {region_set} contains unknown provinces: {', '.join(sorted(unknown))}"
        )
    return selected


def _calculate(
    store: NormalizedStore,
    activities,
    constants: dict[str, float],
    constant_ids: dict[str, str],
) -> tuple[list[EnergyResult], list[EmissionResult]]:
    energy: list[EnergyResult] = []
    direct: list[EmissionResult] = []
    for activity in activities:
        if activity.stage == "WA":
            energy.extend(wa.calculate(activity, store))
        elif activity.stage == "WTD":
            energy.extend(wtd.calculate(activity, store))
        elif activity.stage == "WU":
            energy.extend(wu.calculate(activity, store, constants, constant_ids))
        elif activity.stage == "WCT":
            energy.extend(wct.calculate_energy(activity, store))
            direct.extend(wct.calculate_direct(activity, store, constants, constant_ids))
        else:
            raise DataContractError(f"Unknown scientific stage: {activity.stage}")
    return energy, [indirect_emission(row, store) for row in energy] + direct


def _summaries(activities, energy: list[EnergyResult], emissions: list[EmissionResult], scenario: str):
    energy_by_key: dict[tuple[str, str, int], float] = defaultdict(float)
    emissions_by_scope: dict[tuple[str, str, int, str], float] = defaultdict(float)
    for row in energy:
        energy_by_key[(row.process_id, row.province, row.year)] += row.energy_gj
    for row in emissions:
        emissions_by_scope[(row.process_id, row.province, row.year, row.scope)] += row.emissions_kg_co2e

    process_rows: list[dict[str, object]] = []
    for activity in activities:
        key = (activity.process_id, activity.province, activity.year)
        indirect = emissions_by_scope.get((*key, "indirect_energy"), 0.0)
        direct = emissions_by_scope.get((*key, "direct_process"), 0.0)
        material = emissions_by_scope.get((*key, "indirect_material"), 0.0)
        total = indirect + direct + material
        process_rows.append(
            {
                "scenario": scenario,
                "stage": activity.stage,
                "sector": activity.sector,
                "process_id": activity.process_id,
                "province": activity.province,
                "year": activity.year,
                "activity_id": activity.activity_id,
                "activity_water_m3": "" if activity.water_m3 is None else activity.water_m3,
                "energy_gj": energy_by_key.get(key, 0.0),
                "indirect_energy_kg_co2e": indirect,
                "direct_process_kg_co2e": direct,
                "indirect_material_kg_co2e": material,
                "total_emissions_kg_co2e": total,
                "total_emissions_mt_co2e": total / 1_000_000_000.0,
                "scientific_status": "validated",
            }
        )

    grouped: dict[tuple[str, str, int], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    process_sets: dict[tuple[str, str, int], set[str]] = defaultdict(set)
    missing_water: Counter[tuple[str, str, int]] = Counter()
    numeric_fields = (
        "energy_gj", "indirect_energy_kg_co2e", "direct_process_kg_co2e",
        "indirect_material_kg_co2e", "total_emissions_kg_co2e",
    )
    for row in process_rows:
        key = (str(row["stage"]), str(row["province"]), int(row["year"]))
        process_sets[key].add(str(row["process_id"]))
        if row["activity_water_m3"] == "":
            missing_water[key] += 1
        else:
            grouped[key]["activity_water_m3"] += float(row["activity_water_m3"])
        for field in numeric_fields:
            grouped[key][field] += float(row[field])

    stage_rows: list[dict[str, object]] = []
    for stage, province, year in sorted(grouped):
        values = grouped[(stage, province, year)]
        total = values["total_emissions_kg_co2e"]
        stage_rows.append(
            {
                "scenario": scenario,
                "stage": stage,
                "province": province,
                "year": year,
                "process_count": len(process_sets[(stage, province, year)]),
                "activity_water_m3_nonmissing_sum": values["activity_water_m3"],
                "activity_water_missing_count": missing_water[(stage, province, year)],
                **{field: values[field] for field in numeric_fields},
                "total_emissions_mt_co2e": total / 1_000_000_000.0,
                "scientific_status": "validated",
            }
        )

    national_grouped: dict[tuple[str, int], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for row in stage_rows:
        key = (str(row["stage"]), int(row["year"]))
        national_grouped[key]["energy_gj"] += float(row["energy_gj"])
        national_grouped[key]["emissions_kg_co2e"] += float(row["total_emissions_kg_co2e"])
    national_rows = [
        {
            "scenario": scenario,
            "stage": stage,
            "year": year,
            "energy_gj": values["energy_gj"],
            "energy_billion_gj": values["energy_gj"] / 1_000_000_000.0,
            "emissions_kg_co2e": values["emissions_kg_co2e"],
            "emissions_mt_co2e": values["emissions_kg_co2e"] / 1_000_000_000.0,
        }
        for (stage, year), values in sorted(national_grouped.items())
    ]
    period_grouped: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for row in national_rows:
        stage = str(row["stage"])
        period_grouped[stage]["energy_gj"] += float(row["energy_gj"])
        period_grouped[stage]["emissions_kg_co2e"] += float(row["emissions_kg_co2e"])
    period_rows = [
        {
            "scenario": scenario,
            "stage": stage,
            "start_year": min(int(row["year"]) for row in national_rows),
            "end_year": max(int(row["year"]) for row in national_rows),
            "energy_gj": values["energy_gj"],
            "energy_billion_gj": values["energy_gj"] / 1_000_000_000.0,
            "emissions_kg_co2e": values["emissions_kg_co2e"],
            "emissions_mt_co2e": values["emissions_kg_co2e"] / 1_000_000_000.0,
        }
        for stage, values in sorted(period_grouped.items())
    ]
    return process_rows, stage_rows, national_rows, period_rows


def build_deterministic_state(config: AppConfig) -> DeterministicState:
    """Evaluate the scientific kernel without creating output files."""

    constants, model_parameters = load_model_parameters(config.parameters.model_registry)
    constant_ids = {row.name: row.parameter_id for row in model_parameters}
    store = NormalizedStore(config.data.root)

    expected_provinces = _read_region_set(
        config.data.schema_root, config.domain.region_set
    )
    expected_processes = _read_vocab(config.data.schema_root / "processes.csv", "process_id")
    expected_years = set(range(config.domain.start_year, config.domain.end_year + 1))
    activities = [
        row for row in store.activities
        if row.province in expected_provinces and row.year in expected_years
    ]
    efficiency_bounds = load_boiler_efficiency_bounds(config.parameters.model_registry.parent / "physical_bounds.json")
    for activity in activities:
        if activity.sector == "industrial" and activity.process_id != "WU_2_18":
            eta = store.one_parameter("boiler_efficiency", activity.process_id, activity.province, activity.year)
            if eta.value is None or not efficiency_bounds["minimum"] <= eta.value <= efficiency_bounds["maximum"]:
                raise DataContractError(f"Boiler efficiency outside registered absolute bounds: {activity.activity_id}")
    energy, emissions = _calculate(store, activities, constants, constant_ids)
    registered_result_ids = {
        *(row.parameter_id for row in store.parameters),
        *(row.share_id for rows in store.shares_by_process_group.values() for row in rows),
        *(row.parameter_id for row in model_parameters),
    }
    validations = validate_run(
        activities,
        energy,
        emissions,
        expected_provinces=expected_provinces,
        expected_years=expected_years,
        expected_processes=expected_processes,
        registered_result_ids=registered_result_ids,
    )
    process_rows, stage_rows, national_rows, period_rows = _summaries(
        activities, energy, emissions, config.run.scenario
    )
    return DeterministicState(
        store=store,
        constants=constants,
        constant_ids=constant_ids,
        activities=activities,
        energy=energy,
        emissions=emissions,
        validations=validations,
        process_rows=process_rows,
        stage_rows=stage_rows,
        national_rows=national_rows,
        period_rows=period_rows,
    )


def run_deterministic(config: AppConfig) -> dict[str, Any]:
    verification = verify_data_package(
        config.data.root, config.data.dataset_id, config.data.version
    )
    state = build_deterministic_state(config)
    constants = state.constants
    activities = state.activities
    energy = state.energy
    emissions = state.emissions
    validations = state.validations
    process_rows = state.process_rows
    stage_rows = state.stage_rows
    national_rows = state.national_rows
    period_rows = state.period_rows
    failures = [row for row in validations if row["severity"] == "P0" and row["status"] == "FAIL"]

    run_id = make_run_id(config)
    output_dir = (config.output.root / run_id).resolve()
    try:
        output_dir.relative_to(config.output.root.resolve())
    except ValueError as exc:
        raise DataContractError(f"Run output escapes configured output root: {output_dir}") from exc
    if output_dir.exists():
        raise DataContractError(f"Run directory already exists and will not be overwritten: {output_dir}")
    output_dir.mkdir(parents=True)

    write_rows(output_dir / "energy_by_process_carrier.csv", (row.as_row() for row in energy), ENERGY_COLUMNS)
    write_rows(output_dir / "emissions_by_component.csv", (row.as_row() for row in emissions), EMISSION_COLUMNS)
    process_columns = [
        "scenario", "stage", "sector", "process_id", "province", "year", "activity_id",
        "activity_water_m3", "energy_gj", "indirect_energy_kg_co2e",
        "direct_process_kg_co2e", "indirect_material_kg_co2e", "total_emissions_kg_co2e",
        "total_emissions_mt_co2e",
    ]
    stage_columns = [
        "scenario", "stage", "province", "year", "process_count",
        "activity_water_m3_nonmissing_sum", "activity_water_missing_count", "energy_gj",
        "indirect_energy_kg_co2e", "direct_process_kg_co2e", "indirect_material_kg_co2e",
        "total_emissions_kg_co2e", "total_emissions_mt_co2e",
    ]
    write_rows(output_dir / "process_summary.csv", process_rows, process_columns)
    system_year_groups = defaultdict(lambda: defaultdict(float))
    for source in national_rows:
        values = system_year_groups[int(source["year"])]
        values["energy_gj"] += float(source["energy_gj"])
        values["emissions_kg_co2e"] += float(source["emissions_kg_co2e"])
    system_year_rows = [
        {"scenario": config.run.scenario, "year": year, **values,
         "energy_billion_gj": values["energy_gj"] / 1e9,
         "emissions_mt_co2e": values["emissions_kg_co2e"] / 1e9}
        for year, values in sorted(system_year_groups.items())
    ]
    system_columns = ["scenario", "year", "energy_gj", "energy_billion_gj", "emissions_kg_co2e", "emissions_mt_co2e"]
    write_rows(output_dir / "national_system_year_summary.csv", system_year_rows, system_columns)
    system_energy = sum(float(row["energy_gj"]) for row in system_year_rows)
    system_emissions = sum(float(row["emissions_kg_co2e"]) for row in system_year_rows)
    write_rows(output_dir / "national_system_period_summary.csv",
               [{"scenario": config.run.scenario, "start_year": config.domain.start_year, "end_year": config.domain.end_year,
                 "energy_gj": system_energy, "energy_billion_gj": system_energy / 1e9,
                 "emissions_kg_co2e": system_emissions, "emissions_mt_co2e": system_emissions / 1e9}],
               ["scenario", "start_year", "end_year", *system_columns[2:]])
    write_rows(output_dir / "stage_summary.csv", stage_rows, stage_columns)
    write_rows(
        output_dir / "national_stage_year_summary.csv",
        national_rows,
        ["scenario", "stage", "year", "energy_gj", "energy_billion_gj", "emissions_kg_co2e", "emissions_mt_co2e"],
    )
    write_rows(
        output_dir / "national_stage_period_summary.csv",
        period_rows,
        ["scenario", "stage", "start_year", "end_year", "energy_gj", "energy_billion_gj", "emissions_kg_co2e", "emissions_mt_co2e"],
    )
    input_files = [
        config.data.root / name
        for name in ("activity.csv", "activity_components.csv", "energy_shares.csv", "parameter_values.csv")
    ]
    provenance_files = [
        *input_files,
        config.data.root / "dataset.json",
        config.parameters.model_registry,
        config.parameters.model_registry.parent / "physical_bounds.json",
        config.project_root / "src" / "wecam" / "equations.py",
        config.config_path,
    ]
    current_files = [path for path in output_dir.iterdir() if path.is_file()]
    manifest = {
        "model": config.model.name,
        "model_version": config.model.version,
        "data_version": config.data.version,
        "run_id": run_id,
        "scenario": config.run.scenario,
        "mode": "deterministic",
        "run_status": "failed_validation" if failures else "passed_scientific_validation",
        "scope": {
            "region_set": config.domain.region_set,
            "province_count": len({row.province for row in activities}),
            "start_year": config.domain.start_year,
            "end_year": config.domain.end_year,
            "process_count": len({row.process_id for row in activities}),
            "stages": ["WA", "WTD", "WU", "WCT"],
        },
        "data_package_verification": verification.to_dict(),
        "input_inventory": [
            {
                "path": path.relative_to(config.project_root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in provenance_files
        ],
        "row_counts": {
            "national_system_year_summary": len(system_year_rows),
            "national_system_period_summary": 1,
            "activities": len(activities),
            "energy": len(energy),
            "emissions": len(emissions),
            "process_summary": len(process_rows),
            "stage_summary": len(stage_rows),
            "national_stage_year_summary": len(national_rows),
            "national_stage_period_summary": len(period_rows),
            "validation_checks": len(validations),
            "blocking_failures": len(failures),
        },
        "scientific_rules": {
            "direct_process_steam_attributed_input_energy": True,
            "additional_boiler_system_loss_energy": False,
            "power_once_through_abstraction_excluded_in_WU": True,
            "power_once_through_pumping_intensity_kwh_per_m3": constants["once_through_cooling_intensity"],
            "sludge_load_unit": "kg BOD equivalent",
            "sludge_mass_basis": "dry sludge",
            "synthetic_missing_values": False,
            "silent_default_values": False,
            "activity_water_duplicated_by_carrier": False,
            "wtd3_parallel_electric_and_thermal_intensities": True,
            "wct_direct_and_indirect_components": True,
            "wct_ch4_degradable_load_floor_zero": True,
            "gwp_assessment": "IPCC_AR5_GWP100",
            "gwp_ch4": constants["gwp_ch4"],
            "gwp_n2o": constants["gwp_n2o"],
        },
        "output_manifest_entries": len(current_files) + 1,
    }
    dataset_metadata = json.loads((config.data.root / "dataset.json").read_text(encoding="utf-8"))
    if "input_profile" in dataset_metadata:
        manifest["scenario_context"] = {key: dataset_metadata.get(key) for key in (
            "input_profile", "scenario_id", "energy_path", "water_policy", "scientific_status",
            "research_ready", "build_signature", "assumptions", "historical_anchor_alignment_issues")}
        manifest["run_status"] = "failed_validation" if failures else "passed_kernel_validation"
    write_json(output_dir / "run_manifest.json", manifest)
    manifest_entries = len(list(output_dir.iterdir()))
    if failures:
        details = "\n".join(
            f"  {row['check_id']}: {row['message']} "
            f"(observed={row['observed']}; expected={row['expected']})"
            for row in failures
        )
        raise ValidationGateError(
            f"Run {run_id} failed {len(failures)} blocking validation checks:\n"
            f"{details}\nResult directory: {output_dir}"
        )
    return {
        **manifest,
        "output_dir": str(output_dir),
        "output_manifest_entries": manifest_entries,
    }
