"""Blocking scientific and structural validation for deterministic results."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from wecam.data.models import Activity, EmissionResult, EnergyResult


def validate_run(
    activities: list[Activity],
    energy: list[EnergyResult],
    emissions: list[EmissionResult],
    *,
    expected_provinces: set[str],
    expected_years: set[int],
    expected_processes: set[str],
    registered_result_ids: set[str],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []

    def add(
        check_id: str,
        scope: str,
        observed: object,
        expected: object,
        passed: bool,
        message: str,
        severity: str = "P0",
    ) -> None:
        rows.append(
            {
                "check_id": check_id,
                "scope": scope,
                "severity": severity,
                "status": "PASS" if passed else "FAIL",
                "observed": observed,
                "expected": expected,
                "message": message,
            }
        )

    expected_activity_count = len(expected_provinces) * len(expected_years) * len(expected_processes)
    keys = [(row.process_id, row.province, row.year) for row in activities]
    add(
        "SCI-IN-001",
        "activity",
        len(activities),
        expected_activity_count,
        len(activities) == expected_activity_count,
        "The configured process-region-year activity grid is complete.",
    )
    add(
        "SCI-IN-002", "activity", len(keys) - len(set(keys)), 0, len(keys) == len(set(keys)),
        "Activity primary keys are unique."
    )
    negative_activity = sum(
        1 for row in activities if row.water_m3 is not None and row.water_m3 < 0
    )
    add("SCI-IN-003", "activity", negative_activity, 0, negative_activity == 0, "Activity water is never negative.")
    observed_processes = {row.process_id for row in activities}
    add(
        "SCI-IN-004", "process", len(observed_processes), len(expected_processes),
        observed_processes == expected_processes, "All configured processes are represented."
    )
    observed_provinces = {row.province for row in activities}
    add(
        "SCI-IN-005", "province", len(observed_provinces), len(expected_provinces),
        observed_provinces == expected_provinces, "All configured provincial regions are represented."
    )
    observed_years = {row.year for row in activities}
    add(
        "SCI-IN-006", "year", f"{min(observed_years)}-{max(observed_years)}", f"{min(expected_years)}-{max(expected_years)}",
        observed_years == expected_years, "All configured years are represented."
    )
    stages = Counter(row.stage for row in activities)
    add(
        "SCI-IN-007", "stage", ";".join(sorted(stages)), "WA;WCT;WTD;WU",
        set(stages) == {"WA", "WTD", "WU", "WCT"}, "All four scientific stages are represented."
    )

    energy_ids = [row.energy_id for row in energy]
    add(
        "SCI-ENE-001", "energy", len(energy_ids) - len(set(energy_ids)), 0,
        len(energy_ids) == len(set(energy_ids)), "Energy result IDs are unique."
    )
    bad_energy = sum(
        1 for row in energy
        if not math.isfinite(row.energy_value)
        or row.energy_value < 0
        or not math.isfinite(row.energy_gj)
        or row.energy_gj < 0
    )
    add("SCI-ENE-002", "energy", bad_energy, 0, bad_energy == 0, "Energy values are finite and non-negative.")
    bad_units = sum(
        1 for row in energy if row.unit != ("kWh" if row.carrier == "ELC" else "GJ")
    )
    add("SCI-ENE-003", "energy", bad_units, 0, bad_units == 0, "Carrier-specific energy units are canonical.")

    emission_ids = [row.emission_id for row in emissions]
    add(
        "SCI-EMI-001", "emissions", len(emission_ids) - len(set(emission_ids)), 0,
        len(emission_ids) == len(set(emission_ids)), "Emission result IDs are unique."
    )
    bad_emissions = sum(
        1 for row in emissions
        if not math.isfinite(row.emissions_kg_co2e) or row.emissions_kg_co2e < 0
    )
    add("SCI-EMI-002", "emissions", bad_emissions, 0, bad_emissions == 0, "Emissions are finite and non-negative.")
    wct_scopes = {row.scope for row in emissions if row.stage == "WCT"}
    expected_wct_scopes = {"direct_process", "indirect_energy", "indirect_material"}
    add(
        "SCI-WCT-001", "WCT", ";".join(sorted(wct_scopes)), ";".join(sorted(expected_wct_scopes)),
        expected_wct_scopes.issubset(wct_scopes),
        "Wastewater accounting retains indirect energy, direct process and indirect material emissions."
    )

    methane_floor_keys = {("Guangxi", 2018), ("Hainan", 2018), ("Tibet", 2014), ("Tibet", 2018)}
    applicable_floor_keys = methane_floor_keys & {(row.province, row.year) for row in activities}
    methane_rows = {
        (row.province, row.year): row.emissions_kg_co2e
        for row in emissions
        if row.process_id == "WCT_2" and row.component == "treatment_ch4"
    }
    floor_ok = all(methane_rows.get(key) == 0.0 for key in applicable_floor_keys)
    add(
        "SCI-WCT-002", "WCT/treatment_ch4", sum(methane_rows.get(key) == 0.0 for key in applicable_floor_keys),
        len(applicable_floor_keys), floor_ok,
        "The degradable-load lower bound prevents negative methane for registered boundary cases."
    )

    required_desalination_years = (
        expected_years & {2022, 2023} if "Guangxi" in expected_provinces else set()
    )
    gx = [
        row for row in energy
        if row.process_id == "WTD_3" and row.province == "Guangxi" and row.year in required_desalination_years
    ]
    gx_by_year: dict[int, set[str]] = defaultdict(set)
    for row in gx:
        gx_by_year[row.year].add(row.carrier)
    gx_ok = all(gx_by_year[year] == {"ELC", "COA"} for year in required_desalination_years)
    add(
        "SCI-WTD-001", "WTD_3/Guangxi", str(dict(gx_by_year)),
        "ELC+COA for applicable years" if required_desalination_years else "not applicable",
        gx_ok,
        "Electric and thermal desalination intensities reference the same activity water."
    )

    activity_ids = {row.activity_id for row in activities}
    bad_activity_refs = sum(row.activity_id not in activity_ids for row in [*energy, *emissions])
    add("SCI-LIN-001", "lineage", bad_activity_refs, 0, bad_activity_refs == 0, "Every result references a registered activity.")
    missing_formula = sum(not row.formula_id for row in [*energy, *emissions])
    add("SCI-LIN-002", "lineage", missing_formula, 0, missing_formula == 0, "Every result records a formula ID.")
    unknown_parameter_refs = 0
    for row in [*energy, *emissions]:
        for reference in filter(None, row.parameter_ids.split("|")):
            if reference not in registered_result_ids:
                unknown_parameter_refs += 1
    add(
        "SCI-LIN-003", "lineage", unknown_parameter_refs, 0, unknown_parameter_refs == 0,
        "Every result parameter/share reference resolves to an input registry row."
    )

    zero_process_energy: dict[str, float] = defaultdict(float)
    zero_process_emissions: dict[str, float] = defaultdict(float)
    for row in energy:
        if row.process_id in {"WA_1_2", "WU_1_4", "WU_1_5"}:
            zero_process_energy[row.process_id] += row.energy_gj
    for row in emissions:
        if row.process_id in {"WA_1_2", "WU_1_4", "WU_1_5"}:
            zero_process_emissions[row.process_id] += row.emissions_kg_co2e
    structural_zero_ok = all(
        zero_process_energy[process] == 0.0 and zero_process_emissions[process] == 0.0
        for process in {"WA_1_2", "WU_1_4", "WU_1_5"}
    )
    add(
        "SCI-ZERO-001", "structural_zero", str(dict(zero_process_energy)), "exact zero",
        structural_zero_ok, "Registered zero-energy processes remain exactly zero without dropping activities."
    )
    return rows
