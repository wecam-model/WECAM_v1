from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .. import __version__
from ..config import AppConfig
from ..exceptions import DataContractError, ValidationGateError
from ..run_context import make_run_id
from ..reporting.csv_writer import output_columns
from ..data_io.files import sha256_file
from .compiled_model import CompiledModel, SHARED_SERVICE_FACTORS, compile_model
from .registry import HISTORICAL_REGISTRY_COUNTS, UncertaintyDefinition, bind_boiler_efficiency_bounds, load_registry
from .sampling import sample_factors, sample_sha256


PERCENTILES = (2.5, 5.0, 25.0, 50.0, 75.0, 95.0, 97.5)


def _write_csv(path: Path, rows: Iterable[dict[str, Any]], columns: list[str]) -> int:
    columns = output_columns(columns)
    count = 0
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})
            count += 1
    return count


def _json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _hash_payload(payload: Any) -> str:
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _stats(matrix: np.ndarray, percentiles: tuple[float, ...] = PERCENTILES) -> dict[str, np.ndarray]:
    values = np.asarray(matrix)
    result = {
        "mean": np.mean(values, axis=0),
        "std": np.std(values, axis=0, ddof=1) if values.shape[0] > 1 else np.zeros(values.shape[1]),
        "min": np.min(values, axis=0),
        "max": np.max(values, axis=0),
    }
    percentile_values = np.percentile(values, percentiles, axis=0)
    for index, percentile in enumerate(percentiles):
        result[f"p{str(percentile).replace('.', '_')}"] = percentile_values[index]
    return result


def _stat_columns(prefix: str, include_percentiles: bool = True) -> list[str]:
    columns = [f"{prefix}_deterministic", f"{prefix}_mean", f"{prefix}_std", f"{prefix}_cv", f"{prefix}_min"]
    if include_percentiles:
        columns.extend(f"{prefix}_p{str(value).replace('.', '_')}" for value in PERCENTILES)
    columns.append(f"{prefix}_max")
    return columns


def _stat_row(
    prefix: str,
    deterministic: float,
    stats: dict[str, np.ndarray],
    index: int,
    *,
    include_percentiles: bool = True,
    significant_digits: int | None = None,
) -> dict[str, float]:
    def clean(value: float) -> float:
        return value if significant_digits is None else float(f"{value:.{significant_digits}g}")

    mean = float(stats["mean"][index])
    row: dict[str, float] = {
        f"{prefix}_deterministic": clean(deterministic),
        f"{prefix}_mean": clean(mean),
        f"{prefix}_std": clean(float(stats["std"][index])),
        f"{prefix}_cv": clean(0.0 if mean == 0 else float(stats["std"][index]) / abs(mean)),
        f"{prefix}_min": clean(float(stats["min"][index])),
        f"{prefix}_max": clean(float(stats["max"][index])),
    }
    if include_percentiles:
        for value in PERCENTILES:
            key = f"p{str(value).replace('.', '_')}"
            row[f"{prefix}_{key}"] = clean(float(stats[key][index]))
    return row


def _open_memmap(path: Path, shape: tuple[int, int], *, resume: bool) -> np.memmap:
    return np.memmap(path, dtype="float64", mode="r+" if resume else "w+", shape=shape)


def _save_process_state(path: Path, state: dict[str, np.ndarray]) -> None:
    np.savez(path, **state)


def _load_process_state(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as payload:
        return {key: payload[key].copy() for key in payload.files}


def _update_process_state(state: dict[str, np.ndarray], energy: np.ndarray, emissions: np.ndarray) -> None:
    state["energy_sum"] += energy.sum(axis=0)
    state["energy_sumsq"] += np.square(energy).sum(axis=0)
    state["energy_min"] = np.minimum(state["energy_min"], energy.min(axis=0))
    state["energy_max"] = np.maximum(state["energy_max"], energy.max(axis=0))
    state["emissions_sum"] += emissions.sum(axis=0)
    state["emissions_sumsq"] += np.square(emissions).sum(axis=0)
    state["emissions_min"] = np.minimum(state["emissions_min"], emissions.min(axis=0))
    state["emissions_max"] = np.maximum(state["emissions_max"], emissions.max(axis=0))


def _evaluate_range(
    model: CompiledModel,
    factors: np.ndarray,
    factor_index: dict[str, int],
    start: int,
    end: int,
) -> tuple[int, int, tuple[np.ndarray, ...], float]:
    started = time.perf_counter()
    values = model.evaluate(factors[start:end], factor_index, include_detail_groups=True)
    return start, end, values, time.perf_counter() - started


def _evaluated_chunks(
    model: CompiledModel,
    factors: np.ndarray,
    factor_index: dict[str, int],
    start_iteration: int,
    chunk_size: int,
    workers: int,
):
    ranges = [
        (start, min(start + chunk_size, factors.shape[0]))
        for start in range(start_iteration, factors.shape[0], chunk_size)
    ]
    if workers == 1:
        for start, end in ranges:
            yield _evaluate_range(model, factors, factor_index, start, end)
        return
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="wecam-mc") as executor:
        for batch_start in range(0, len(ranges), workers):
            batch = ranges[batch_start : batch_start + workers]
            futures = [
                executor.submit(_evaluate_range, model, factors, factor_index, start, end)
                for start, end in batch
            ]
            for future in futures:
                yield future.result()


def _process_stats(state: dict[str, np.ndarray], n: int, prefix: str) -> dict[str, np.ndarray]:
    total = state[f"{prefix}_sum"]
    total_sq = state[f"{prefix}_sumsq"]
    mean = total / n
    if n > 1:
        variance = np.maximum((total_sq - n * np.square(mean)) / (n - 1), 0.0)
    else:
        variance = np.zeros_like(mean)
    return {
        "mean": mean,
        "std": np.sqrt(variance),
        "min": state[f"{prefix}_min"],
        "max": state[f"{prefix}_max"],
    }


def _sample_summary_rows(
    definitions: list[UncertaintyDefinition], factors: np.ndarray
) -> Iterable[dict[str, Any]]:
    stats = _stats(factors)
    for index, definition in enumerate(definitions):
        row = {
            "uncertainty_id": definition.uncertainty_id,
            "distribution": definition.distribution,
            "target_mean": definition.mean,
            "target_std": definition.std,
            "registered_lower": "" if definition.lower is None else definition.lower,
            "registered_upper": "" if definition.upper is None else definition.upper,
        }
        row.update(_stat_row("factor", definition.mean, stats, index))
        yield row


def _convergence_rows(
    national_energy: np.ndarray,
    national_emissions: np.ndarray,
    national_keys: list[tuple[str, int]],
) -> list[dict[str, Any]]:
    n_iterations = national_energy.shape[0]
    checkpoints = sorted({value for value in (100, 500, 1000, 2000, 5000, 10000) if value <= n_iterations} | {n_iterations})
    rows: list[dict[str, Any]] = []
    for stage in sorted({stage for stage, _ in national_keys}):
        positions = [index for index, key in enumerate(national_keys) if key[0] == stage]
        for metric, matrix in (("energy_gj", national_energy), ("emissions_kg_co2e", national_emissions)):
            period_draws = np.asarray(matrix[:, positions]).sum(axis=1)
            final_mean = float(np.mean(period_draws))
            final_p2_5, final_p50, final_p97_5 = np.percentile(period_draws, [2.5, 50, 97.5])
            for sample_size in checkpoints:
                values = period_draws[:sample_size]
                mean = float(np.mean(values))
                p2_5, p50, p97_5 = (float(value) for value in np.percentile(values, [2.5, 50, 97.5]))
                rows.append(
                    {
                        "stage": stage,
                        "metric": metric,
                        "sample_size": sample_size,
                        "mean": mean,
                        "p2_5": p2_5,
                        "p50": p50,
                        "p97_5": p97_5,
                        "mean_relative_change_vs_final": 0.0 if final_mean == 0 else (mean - final_mean) / abs(final_mean),
                        "p2_5_relative_change_vs_final": 0.0 if final_p2_5 == 0 else (p2_5 - final_p2_5) / abs(final_p2_5),
                        "p50_relative_change_vs_final": 0.0 if final_p50 == 0 else (p50 - final_p50) / abs(final_p50),
                        "p97_5_relative_change_vs_final": 0.0 if final_p97_5 == 0 else (p97_5 - final_p97_5) / abs(final_p97_5),
                    }
                )
    return rows


def _period_matrices(
    national_energy: np.ndarray,
    national_emissions: np.ndarray,
    national_keys: list[tuple[str, int]],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    stages = ["WA", "WTD", "WU", "WCT"]
    energy = np.column_stack(
        [national_energy[:, [index for index, key in enumerate(national_keys) if key[0] == stage]].sum(axis=1) for stage in stages]
    )
    emissions = np.column_stack(
        [national_emissions[:, [index for index, key in enumerate(national_keys) if key[0] == stage]].sum(axis=1) for stage in stages]
    )
    return stages, energy, emissions


def system_year_matrix(values: np.ndarray, keys: list[tuple[str, int]]) -> tuple[list[int], np.ndarray]:
    """Sum paired Stage draws, then report quantiles of the resulting total."""
    if values.ndim != 2 or values.shape[1] != len(keys) or len(set(keys)) != len(keys):
        raise DataContractError("System aggregation requires unique Stage-year keys and aligned draws")
    years = sorted({year for _, year in keys})
    for year in years:
        if {stage for stage, candidate in keys if candidate == year} != {"WA", "WTD", "WU", "WCT"}:
            raise DataContractError(f"System total requires all four Stages for year {year}")
    return years, np.column_stack([
        values[:, [index for index, key in enumerate(keys) if key[1] == year]].sum(axis=1)
        for year in years
    ])


def _rank_columns(values: np.ndarray) -> np.ndarray:
    ranked = np.empty_like(values, dtype=np.float64)
    for column in range(values.shape[1]):
        order = np.argsort(values[:, column], kind="mergesort")
        sorted_values = values[order, column]
        starts = np.r_[0, np.flatnonzero(np.diff(sorted_values)) + 1]
        ends = np.r_[starts[1:], values.shape[0]]
        for start, end in zip(starts, ends, strict=True):
            ranked[order[start:end], column] = (start + 1 + end) / 2.0
    return ranked


def _sensitivity_rows(
    definitions: list[UncertaintyDefinition],
    factors: np.ndarray,
    stages: list[str],
    period_energy: np.ndarray,
    period_emissions: np.ndarray,
) -> list[dict[str, Any]]:
    factor_ranks = _rank_columns(factors)
    factor_centered = factor_ranks - factor_ranks.mean(axis=0)
    factor_norm = np.sqrt(np.square(factor_centered).sum(axis=0))
    rows: list[dict[str, Any]] = []
    for metric, outputs in (("energy_gj", period_energy), ("emissions_kg_co2e", period_emissions)):
        output_ranks = _rank_columns(outputs)
        output_centered = output_ranks - output_ranks.mean(axis=0)
        output_norm = np.sqrt(np.square(output_centered).sum(axis=0))
        denominator = factor_norm[:, None] * output_norm[None, :]
        numerator = factor_centered.T @ output_centered
        correlations = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
        for stage_index, stage in enumerate(stages):
            stage_rows = []
            for uncertainty_index, definition in enumerate(definitions):
                rho = float(correlations[uncertainty_index, stage_index])
                stage_rows.append(
                    {
                        "stage": stage,
                        "metric": metric,
                        "uncertainty_id": definition.uncertainty_id,
                        "spearman_rho": rho,
                        "absolute_spearman_rho": abs(rho),
                    }
                )
            stage_rows.sort(key=lambda row: (-row["absolute_spearman_rho"], row["uncertainty_id"]))
            for rank, row in enumerate(stage_rows, start=1):
                row["rank_within_stage_metric"] = rank
                rows.append(row)
    return rows


def _validation_rows(
    config: dict[str, Any],
    profile_name: str,
    definitions: list[UncertaintyDefinition],
    factors: np.ndarray,
    model: CompiledModel,
    process_state: dict[str, np.ndarray],
    convergence_rows: list[dict[str, Any]],
    sensitivity_rows: list[dict[str, Any]],
    source_hashes_complete: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def add(check_id: str, scope: str, severity: str, observed: Any, expected: Any, passed: bool, message: str) -> None:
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

    n = factors.shape[0]
    add("MC-CFG-001", "profile", "P0", profile_name, "registered profile", profile_name in config["profiles"], "Unified run profile is registered.")
    expected_factors = model.compile_diagnostics["expected_registry_factor_count"]
    unique_factors = len({row.uncertainty_id for row in definitions})
    add("MC-REG-001", "registry", "P0", len(definitions), expected_factors, len(definitions) == expected_factors, "Registry size matches the compiled factor scheme.")
    add("MC-REG-002", "registry", "P0", unique_factors, expected_factors, unique_factors == expected_factors, "Uncertainty IDs are unique.")
    energy_diff = float(model.compile_diagnostics["zero_variance_max_abs_energy_gj"])
    emission_diff = float(model.compile_diagnostics["zero_variance_max_abs_emissions_kg_co2e"])
    add("MC-DET-001", "zero_variance_energy", "P0", energy_diff, config["validation"]["zero_variance_absolute_tolerance_energy_gj"], energy_diff <= config["validation"]["zero_variance_absolute_tolerance_energy_gj"], "Compiled uncertainty kernel reconciles to deterministic process energy at unit factors.")
    add("MC-DET-002", "zero_variance_emissions", "P0", emission_diff, config["validation"]["zero_variance_absolute_tolerance_emissions_kg_co2e"], emission_diff <= config["validation"]["zero_variance_absolute_tolerance_emissions_kg_co2e"], "Compiled uncertainty kernel reconciles to deterministic process emissions at unit factors.")
    add("MC-RNG-001", "samples", "P0", bool(np.all(np.isfinite(factors))), True, bool(np.all(np.isfinite(factors))), "All source-level samples are finite.")
    add("MC-RNG-002", "samples", "P0", float(np.min(factors)), ">=0", bool(np.min(factors) >= 0), "All registered non-negative multiplicative factors satisfy their boundary.")
    min_energy = float(np.min(process_state["energy_min"]))
    min_emissions = float(np.min(process_state["emissions_min"]))
    add("MC-OUT-001", "energy", "P0", min_energy, ">=0", min_energy >= -1e-9, "All process energy draws are non-negative.")
    add("MC-OUT-002", "emissions", "P0", min_emissions, ">=0", min_emissions >= -1e-6, "All process emission draws are non-negative.")
    scope = config["scope"]
    n_years = int(scope["end_year"]) - int(scope["start_year"]) + 1
    n_stages = len(scope["stages"])
    expected_process_keys = int(scope["processes"]) * int(scope["regions"]) * n_years
    expected_province_keys = n_stages * int(scope["regions"]) * n_years
    expected_national_keys = n_stages * n_years
    add("MC-KEY-001", "process", "P0", len(model.process_rows), expected_process_keys, len(model.process_rows) == expected_process_keys, "All registered process-province-year keys are retained.")
    add("MC-KEY-002", "province_stage_year", "P0", len(model.province_reducer.keys), expected_province_keys, len(model.province_reducer.keys) == expected_province_keys, "All Stage-province-year keys are retained.")
    add("MC-KEY-003", "national_stage_year", "P0", len(model.national_reducer.keys), expected_national_keys, len(model.national_reducer.keys) == expected_national_keys, "All registered Stage-year keys are retained.")
    wu_years = sum(1 for stage, _year in model.national_reducer.keys if stage == "WU")
    add("MC-WU-001", "WU_joint_iterations", "P0", n * wu_years, n * n_years, wu_years == n_years, "WU has N joint Stage-year samples after its four sectors are summed within each iteration.")
    add("MC-LIN-001", "source_lineage", "P0", source_hashes_complete, True, source_hashes_complete, "Configuration, registry, normalized inputs, deterministic anchor, and code hashes are recorded.")
    production = n == int(config["validation"]["convergence_reference_iterations"])
    convergence_pass = True
    if production:
        comparison_n = int(config["validation"]["convergence_comparison_iterations"])
        comparison = [row for row in convergence_rows if int(row["sample_size"]) == comparison_n]
        convergence_pass = len(comparison) == 8 and all(
            abs(float(row["mean_relative_change_vs_final"])) <= float(config["validation"]["mean_relative_tolerance"])
            and abs(float(row["p2_5_relative_change_vs_final"])) <= float(config["validation"]["tail_relative_tolerance"])
            and abs(float(row["p97_5_relative_change_vs_final"])) <= float(config["validation"]["tail_relative_tolerance"])
            for row in comparison
        )
        observed = f"{sum(1 for row in comparison if abs(float(row['mean_relative_change_vs_final'])) <= float(config['validation']['mean_relative_tolerance']) and abs(float(row['p2_5_relative_change_vs_final'])) <= float(config['validation']['tail_relative_tolerance']) and abs(float(row['p97_5_relative_change_vs_final'])) <= float(config['validation']['tail_relative_tolerance']))}/8"
        expected = "8/8"
    else:
        observed = "diagnostic_nonproduction"
        expected = "production_only"
    add("MC-CONV-001", "convergence", "P0", observed, expected, convergence_pass, "For production, 5,000 versus 10,000 mean and tail changes meet the registered thresholds; smaller profiles are diagnostic.")
    add("MC-CHK-001", "checkpoint", "P0", "completed", "completed", True, "All chunks completed and checkpoint state was finalized.")
    expected_sensitivity = len(definitions) * n_stages * 2
    sensitivity_ok = len(sensitivity_rows) == expected_sensitivity and all(
        math.isfinite(float(row["spearman_rho"])) for row in sensitivity_rows
    )
    add("MC-SEN-001", "sensitivity", "P0", len(sensitivity_rows), expected_sensitivity, sensitivity_ok, "Spearman sensitivity is finite for every factor, Stage and reported metric.")
    return rows


def _source_inventory(config: AppConfig) -> list[dict[str, Any]]:
    project_root = config.project_root
    paths = [
        config.config_path,
        *config.overlay_paths,
        config.data.root / "dataset.json",
        config.parameters.model_registry,
        config.parameters.uncertainty_registry,
        config.parameters.model_registry.parent / "physical_bounds.json",
        project_root / "src" / "wecam" / "execution" / "deterministic.py",
        project_root / "src" / "wecam" / "uncertainty" / "compiled_model.py",
        project_root / "src" / "wecam" / "uncertainty" / "sampling.py",
        project_root / "src" / "wecam" / "uncertainty" / "runner.py",
    ]
    return [
        {
            "role": "uncertainty_source",
            "path": path.relative_to(project_root).as_posix(),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
        for path in paths
    ]


def run_uncertainty(
    app_config: AppConfig,
    *,
    chunk_size_override: int | None = None,
    zero_variance: bool = False,
    resume: bool = False,
    stop_after_chunks: int | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    project_root = app_config.project_root.resolve()
    profile_name = app_config.run.scenario
    run_id = make_run_id(app_config)
    output_dir = (app_config.output.root / run_id).resolve()
    try:
        output_dir.relative_to(app_config.output.root.resolve())
    except ValueError as exc:
        raise DataContractError(f"Run output escapes configured output root: {output_dir}") from exc
    dataset_metadata = json.loads(
        (app_config.data.root / "dataset.json").read_text(encoding="utf-8")
    )
    validation_settings = {
        "zero_variance_absolute_tolerance_energy_gj": 1e-6,
        "zero_variance_absolute_tolerance_emissions_kg_co2e": 0.01,
        "convergence_reference_iterations": 10000,
        "convergence_comparison_iterations": 5000,
        "mean_relative_tolerance": 0.01,
        "tail_relative_tolerance": 0.02,
    }
    config = {
        "model_name": app_config.model.name,
        "core_version": app_config.model.version,
        "data_version": app_config.data.version,
        "method_version": "uncertainty-propagation-v2",
        "profiles": {
            profile_name: {
                "mode": "monte_carlo",
                "n_iterations": app_config.monte_carlo.iterations,
                "chunk_size": app_config.monte_carlo.chunk_size,
                "run_id": run_id,
            }
        },
        "random": {
            "algorithm": "PCG64DXSM",
            "base_seed": app_config.monte_carlo.seed,
            "stream_rule": "SeedSequence(base_seed, sha256(uncertainty_id)[0:64bit])",
            "worker_invariant": True,
        },
        "execution": {
            "backend": (
                "numpy_vectorized" if app_config.run.workers == 1
                else "numpy_vectorized_thread_batches"
            ),
            "workers": app_config.run.workers,
        },
        "reporting": {
            "percentiles": list(PERCENTILES),
            "save_national_stage_year_draws": True,
        },
        "validation": validation_settings,
        "scope": dataset_metadata["scope"],
    }
    profile = dict(config["profiles"][profile_name])
    n_iterations = int(profile["n_iterations"])
    chunk_size = int(chunk_size_override or profile["chunk_size"])
    if chunk_size <= 0:
        raise DataContractError("chunk_size must be positive")
    effective_config = app_config.to_dict()
    effective_config["uncertainty_execution"] = {
        "method_version": config["method_version"],
        "random": config["random"],
        "execution": config["execution"],
        "validation": config["validation"],
        "zero_variance": zero_variance,
    }
    effective_hash = _hash_payload(effective_config)
    if output_dir.exists() and not resume:
        raise DataContractError(f"Run directory already exists and will not be overwritten: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir = output_dir / ".work"
    work_dir.mkdir(exist_ok=True)
    checkpoint_path = work_dir / "checkpoint.json"
    process_state_path = work_dir / "process_state.npz"
    registry_path = app_config.parameters.uncertainty_registry
    definitions = load_registry(registry_path, expected_count=HISTORICAL_REGISTRY_COUNTS)
    registered_ids = {row.uncertainty_id for row in definitions}
    shared_service_factors = set(SHARED_SERVICE_FACTORS) <= registered_ids
    split_power_cooling = "POWER_ENDUSE_EI" in registered_ids
    expected_factors = 36
    if shared_service_factors:
        expected_factors = 27 if split_power_cooling else 28
    if len(definitions) != expected_factors or (split_power_cooling and {"EF_BIO", "EF_SOL"} & registered_ids):
        raise DataContractError("Historical registry does not match a supported sampling scheme")
    model = compile_model(
        app_config, shared_service_factors=shared_service_factors, split_power_cooling=split_power_cooling
    )
    missing = set(model.compile_diagnostics["required_uncertainty_ids"]) - registered_ids
    if missing:
        raise DataContractError(f"Historical registry lacks required uncertainty IDs: {', '.join(sorted(missing))}")
    model.compile_diagnostics.update(
        shared_service_uncertainty_factors=shared_service_factors,
        power_cooling_intensity_factor="POWER_ENDUSE_EI" if split_power_cooling else "WU_IND_COOL_EI",
        wastewater_loads="fixed_province_year_baselines",
        expected_registry_factor_count=expected_factors,
    )
    bounds_path = app_config.parameters.model_registry.parent / "physical_bounds.json"
    definitions, efficiency_bounds = bind_boiler_efficiency_bounds(
        definitions,
        model.compile_diagnostics["boiler_efficiency_baseline_minimum"],
        model.compile_diagnostics["boiler_efficiency_baseline_maximum"],
        bounds_path,
    )
    model.compile_diagnostics["boiler_efficiency_absolute_minimum"] = efficiency_bounds["minimum"]
    effective_config["uncertainty_execution"]["boiler_efficiency_bounds"] = efficiency_bounds
    effective_hash = _hash_payload(effective_config)
    factors, factor_index = sample_factors(
        definitions,
        n_iterations,
        int(config["random"]["base_seed"]),
        zero_variance=zero_variance,
    )
    factors_hash = sample_sha256(factors)
    shapes = {
        "province_energy": (n_iterations, len(model.province_reducer.keys)),
        "province_emissions": (n_iterations, len(model.province_reducer.keys)),
        "national_energy": (n_iterations, len(model.national_reducer.keys)),
        "national_emissions": (n_iterations, len(model.national_reducer.keys)),
        "carrier_energy": (n_iterations, len(model.carrier_keys)),
        "carrier_emissions": (n_iterations, len(model.carrier_keys)),
        "component_emissions": (n_iterations, len(model.component_keys)),
    }
    if resume:
        if not checkpoint_path.exists() or not process_state_path.exists():
            raise DataContractError("Resume requested without a complete checkpoint")
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint["effective_config_sha256"] != effective_hash or checkpoint["sample_sha256"] != factors_hash:
            raise DataContractError("Checkpoint configuration or sample hash mismatch")
        start_iteration = int(checkpoint["next_iteration"])
        process_state = _load_process_state(process_state_path)
        performance_rows = list(checkpoint.get("performance", []))
    else:
        start_iteration = 0
        count = len(model.process_rows)
        process_state = {
            "energy_sum": np.zeros(count),
            "energy_sumsq": np.zeros(count),
            "energy_min": np.full(count, np.inf),
            "energy_max": np.full(count, -np.inf),
            "emissions_sum": np.zeros(count),
            "emissions_sumsq": np.zeros(count),
            "emissions_min": np.full(count, np.inf),
            "emissions_max": np.full(count, -np.inf),
        }
        performance_rows: list[dict[str, Any]] = []
    arrays = {
        name: _open_memmap(work_dir / f"{name}.bin", shape, resume=resume)
        for name, shape in shapes.items()
    }
    chunks_completed_this_call = 0
    for start, end, evaluated, evaluation_seconds in _evaluated_chunks(
        model,
        factors,
        factor_index,
        start_iteration,
        chunk_size,
        int(config["execution"]["workers"]),
    ):
        chunk_started = time.perf_counter()
        energy, emissions, carrier_energy, carrier_emissions, component_emissions = evaluated
        if not np.all(np.isfinite(energy)) or not np.all(np.isfinite(emissions)):
            raise ValidationGateError(f"Non-finite process result in iterations {start + 1}-{end}")
        if float(np.min(energy)) < -1e-9 or float(np.min(emissions)) < -1e-6:
            raise ValidationGateError(f"Negative process result in iterations {start + 1}-{end}")
        province_energy = model.province_reducer.reduce(energy)
        province_emissions = model.province_reducer.reduce(emissions)
        arrays["province_energy"][start:end] = province_energy
        arrays["province_emissions"][start:end] = province_emissions
        arrays["national_energy"][start:end] = model.national_reducer.reduce(province_energy)
        arrays["national_emissions"][start:end] = model.national_reducer.reduce(province_emissions)
        arrays["carrier_energy"][start:end] = carrier_energy
        arrays["carrier_emissions"][start:end] = carrier_emissions
        arrays["component_emissions"][start:end] = component_emissions
        _update_process_state(process_state, energy, emissions)
        duration = evaluation_seconds + (time.perf_counter() - chunk_started)
        performance_rows.append(
            {
                "chunk_number": len(performance_rows) + 1,
                "iteration_start": start + 1,
                "iteration_end": end,
                "iterations": end - start,
                "duration_seconds": duration,
                "iterations_per_second": (end - start) / duration,
                "chunk_size": chunk_size,
            }
        )
        for array in arrays.values():
            array.flush()
        _save_process_state(process_state_path, process_state)
        checkpoint = {
            "status": "in_progress" if end < n_iterations else "simulation_complete",
            "next_iteration": end,
            "n_iterations": n_iterations,
            "effective_config_sha256": effective_hash,
            "sample_sha256": factors_hash,
            "performance": performance_rows,
        }
        _json(checkpoint_path, checkpoint)
        chunks_completed_this_call += 1
        if stop_after_chunks is not None and chunks_completed_this_call >= stop_after_chunks and end < n_iterations:
            return {
                "run_status": "interrupted_checkpoint_available",
                "next_iteration": end,
                "n_iterations": n_iterations,
                "output_dir": str(output_dir),
            }

    province_energy_stats = _stats(arrays["province_energy"])
    province_emission_stats = _stats(arrays["province_emissions"])
    national_energy_stats = _stats(arrays["national_energy"])
    national_emission_stats = _stats(arrays["national_emissions"])
    carrier_energy_stats = _stats(arrays["carrier_energy"])
    carrier_emission_stats = _stats(arrays["carrier_emissions"])
    component_emission_stats = _stats(arrays["component_emissions"])
    process_energy_stats = _process_stats(process_state, n_iterations, "energy")
    process_emission_stats = _process_stats(process_state, n_iterations, "emissions")

    deterministic_factors = np.ones((1, len(definitions)), dtype=np.float64)
    det_energy, det_emissions, det_carrier_energy, det_carrier_emissions, det_component_emissions = model.evaluate(
        deterministic_factors, factor_index, include_detail_groups=True
    )
    det_province_energy = model.province_reducer.reduce(det_energy)[0]
    det_province_emissions = model.province_reducer.reduce(det_emissions)[0]
    det_national_energy = model.national_reducer.reduce(det_province_energy[None, :])[0]
    det_national_emissions = model.national_reducer.reduce(det_province_emissions[None, :])[0]

    national_columns = ["stage", "year", "n_iterations", *_stat_columns("energy_gj"), *_stat_columns("emissions_kg_co2e")]
    national_rows_payload = []
    for index, (stage, year) in enumerate(model.national_reducer.keys):
        row: dict[str, Any] = {"stage": stage, "year": year, "n_iterations": n_iterations}
        row.update(_stat_row("energy_gj", float(det_national_energy[index]), national_energy_stats, index))
        row.update(_stat_row("emissions_kg_co2e", float(det_national_emissions[index]), national_emission_stats, index))
        national_rows_payload.append(row)
    national_rows = _write_csv(output_dir / "national_stage_year_summary.csv", national_rows_payload, national_columns)

    system_years, system_energy = system_year_matrix(arrays["national_energy"], model.national_reducer.keys)
    _, system_emissions = system_year_matrix(arrays["national_emissions"], model.national_reducer.keys)
    _, det_system_energy = system_year_matrix(det_national_energy[None, :], model.national_reducer.keys)
    _, det_system_emissions = system_year_matrix(det_national_emissions[None, :], model.national_reducer.keys)
    system_energy_stats, system_emission_stats = _stats(system_energy), _stats(system_emissions)
    system_payload = []
    for index, year in enumerate(system_years):
        row = {"year": year, "n_iterations": n_iterations}
        row.update(_stat_row("energy_gj", float(det_system_energy[0, index]), system_energy_stats, index))
        row.update(_stat_row("emissions_kg_co2e", float(det_system_emissions[0, index]), system_emission_stats, index))
        system_payload.append(row)
    system_year_count = _write_csv(output_dir / "national_system_year_summary.csv", system_payload, [c for c in national_columns if c != "stage"])
    system_period_energy = system_energy.sum(axis=1, keepdims=True)
    system_period_emissions = system_emissions.sum(axis=1, keepdims=True)
    system_period_row = {"start_year": app_config.domain.start_year, "end_year": app_config.domain.end_year, "n_iterations": n_iterations}
    system_period_row.update(_stat_row("energy_gj", float(det_system_energy.sum()), _stats(system_period_energy), 0))
    system_period_row.update(_stat_row("emissions_kg_co2e", float(det_system_emissions.sum()), _stats(system_period_emissions), 0))
    _write_csv(output_dir / "national_system_period_summary.csv", [system_period_row], list(system_period_row))

    def system_draw_rows():
        for iteration in range(n_iterations):
            for index, year in enumerate(system_years):
                yield {"iteration": iteration + 1, "year": year,
                       "energy_gj": float(system_energy[iteration, index]),
                       "energy_billion_gj": float(system_energy[iteration, index]) / 1e9,
                       "emissions_kg_co2e": float(system_emissions[iteration, index]),
                       "emissions_mt_co2e": float(system_emissions[iteration, index]) / 1e9}
    system_draw_count = _write_csv(output_dir / "national_system_year_draws.csv", system_draw_rows(),
                                  ["iteration", "year", "energy_gj", "energy_billion_gj", "emissions_kg_co2e", "emissions_mt_co2e"])

    province_columns = ["stage", "province", "year", "n_iterations", *_stat_columns("energy_gj"), *_stat_columns("emissions_kg_co2e")]
    province_rows_payload = []
    for index, (stage, province, year) in enumerate(model.province_reducer.keys):
        row = {"stage": stage, "province": province, "year": year, "n_iterations": n_iterations}
        row.update(_stat_row("energy_gj", float(det_province_energy[index]), province_energy_stats, index))
        row.update(_stat_row("emissions_kg_co2e", float(det_province_emissions[index]), province_emission_stats, index))
        province_rows_payload.append(row)
    province_rows = _write_csv(output_dir / "province_stage_year_summary.csv", province_rows_payload, province_columns)

    process_columns = [
        "stage", "sector", "process_id", "province", "year", "activity_id", "n_iterations",
        *_stat_columns("energy_gj", include_percentiles=False),
        *_stat_columns("emissions_kg_co2e", include_percentiles=False),
    ]
    process_rows_payload = []
    for index, source in enumerate(model.process_rows):
        row = {key: source[key] for key in ("stage", "sector", "process_id", "province", "year", "activity_id")}
        row["n_iterations"] = n_iterations
        row.update(_stat_row("energy_gj", float(det_energy[0, index]), process_energy_stats, index, include_percentiles=False, significant_digits=12))
        row.update(_stat_row("emissions_kg_co2e", float(det_emissions[0, index]), process_emission_stats, index, include_percentiles=False, significant_digits=12))
        process_rows_payload.append(row)
    process_rows_count = _write_csv(output_dir / "process_summary.csv", process_rows_payload, process_columns)

    carrier_columns = ["stage", "year", "carrier", "n_iterations", *_stat_columns("energy_gj"), *_stat_columns("indirect_emissions_kg_co2e")]
    carrier_payload = []
    for index, (stage, year, carrier) in enumerate(model.carrier_keys):
        row = {"stage": stage, "year": year, "carrier": carrier, "n_iterations": n_iterations}
        row.update(_stat_row("energy_gj", float(det_carrier_energy[0, index]), carrier_energy_stats, index))
        row.update(_stat_row("indirect_emissions_kg_co2e", float(det_carrier_emissions[0, index]), carrier_emission_stats, index))
        carrier_payload.append(row)
    carrier_rows = _write_csv(output_dir / "national_stage_year_carrier_summary.csv", carrier_payload, carrier_columns)

    component_columns = ["stage", "year", "scope", "component", "gas", "n_iterations", *_stat_columns("emissions_kg_co2e")]
    component_payload = []
    for index, (stage, year, scope, component, gas) in enumerate(model.component_keys):
        row = {"stage": stage, "year": year, "scope": scope, "component": component, "gas": gas, "n_iterations": n_iterations}
        row.update(_stat_row("emissions_kg_co2e", float(det_component_emissions[0, index]), component_emission_stats, index))
        component_payload.append(row)
    component_rows = _write_csv(output_dir / "national_stage_year_emission_component_summary.csv", component_payload, component_columns)

    draw_columns = [
        "iteration", "stage", "year", "energy_gj", "energy_billion_gj",
        "emissions_kg_co2e", "emissions_mt_co2e",
    ]

    def draw_rows():
        for iteration in range(n_iterations):
            for index, (stage, year) in enumerate(model.national_reducer.keys):
                energy_value = float(arrays["national_energy"][iteration, index])
                emission_value = float(arrays["national_emissions"][iteration, index])
                yield {
                    "iteration": iteration + 1,
                    "stage": stage,
                    "year": year,
                    "energy_gj": energy_value,
                    "energy_billion_gj": energy_value / 1_000_000_000.0,
                    "emissions_kg_co2e": emission_value,
                    "emissions_mt_co2e": emission_value / 1_000_000_000.0,
                }

    draw_rows_count = _write_csv(output_dir / "national_stage_year_draws.csv", draw_rows(), draw_columns)
    convergence = _convergence_rows(arrays["national_energy"], arrays["national_emissions"], model.national_reducer.keys)
    convergence_columns = [
        "stage", "metric", "sample_size", "mean", "p2_5", "p50", "p97_5",
        "mean_relative_change_vs_final", "p2_5_relative_change_vs_final",
        "p50_relative_change_vs_final", "p97_5_relative_change_vs_final",
    ]
    convergence_count = _write_csv(output_dir / "convergence_diagnostics.csv", convergence, convergence_columns)
    # Apply the same checkpoint/tail definitions to paired system totals.
    system_convergence = _convergence_rows(system_energy, system_emissions, [("SYSTEM", y) for y in system_years])
    stages, period_energy, period_emissions = _period_matrices(
        arrays["national_energy"], arrays["national_emissions"], model.national_reducer.keys
    )
    deterministic_period_energy = np.asarray(
        [det_national_energy[[index for index, key in enumerate(model.national_reducer.keys) if key[0] == stage]].sum() for stage in stages]
    )
    deterministic_period_emissions = np.asarray(
        [det_national_emissions[[index for index, key in enumerate(model.national_reducer.keys) if key[0] == stage]].sum() for stage in stages]
    )
    period_energy_stats = _stats(period_energy)
    period_emission_stats = _stats(period_emissions)
    period_columns = ["stage", "start_year", "end_year", "n_iterations", *_stat_columns("energy_gj"), *_stat_columns("emissions_kg_co2e")]
    period_payload = []
    for index, stage in enumerate(stages):
        row = {
            "stage": stage,
            "start_year": app_config.domain.start_year,
            "end_year": app_config.domain.end_year,
            "n_iterations": n_iterations,
        }
        row.update(_stat_row("energy_gj", float(deterministic_period_energy[index]), period_energy_stats, index))
        row.update(_stat_row("emissions_kg_co2e", float(deterministic_period_emissions[index]), period_emission_stats, index))
        period_payload.append(row)
    period_rows = _write_csv(output_dir / "national_stage_period_summary.csv", period_payload, period_columns)
    sensitivity = _sensitivity_rows(definitions, factors, stages, period_energy, period_emissions)
    sensitivity_rows_count = _write_csv(
        output_dir / "sensitivity_spearman.csv",
        sensitivity,
        [
            "stage", "metric", "uncertainty_id",
            "spearman_rho", "absolute_spearman_rho", "rank_within_stage_metric",
        ],
    )
    system_sensitivity = _sensitivity_rows(definitions, factors, ["SYSTEM"], system_period_energy, system_period_emissions)
    _write_csv(output_dir / "system_sensitivity_spearman.csv", system_sensitivity,
               ["stage", "metric", "uncertainty_id",
                "spearman_rho", "absolute_spearman_rho", "rank_within_stage_metric"])
    source_inventory = _source_inventory(app_config)
    validation_rows = _validation_rows(
        config,
        profile_name,
        definitions,
        factors,
        model,
        process_state,
        convergence,
        sensitivity,
        source_hashes_complete=all(row["sha256"] for row in source_inventory),
    )
    efficiency_draws = factors[:, factor_index["WU_IND_BOILER_EFF"]]
    sampled_minimum = float(efficiency_draws.min()) * float(efficiency_bounds["baseline_minimum"])
    sampled_maximum = float(efficiency_draws.max()) * float(efficiency_bounds["baseline_maximum"])
    for check_id, scope, observed, expected, passed, message in [
        ("MC-EFF-001", "boiler_efficiency", [sampled_minimum, sampled_maximum], [efficiency_bounds["minimum"], efficiency_bounds["maximum"]],
         sampled_minimum >= efficiency_bounds["minimum"] - 1e-12 and sampled_maximum <= efficiency_bounds["maximum"] + 1e-12,
         "All absolute efficiency draws satisfy registered bounds; no post-sampling clipping."),
        ("MC-SYSTEM-001", "system_energy", float(np.max(np.abs(system_period_energy[:, 0] - period_energy.sum(axis=1)))), "roundoff tolerance",
         bool(np.allclose(system_period_energy[:, 0], period_energy.sum(axis=1), rtol=1e-12, atol=1e-6)),
         "System energy is the sum of four paired Stage draws."),
        ("MC-SYSTEM-002", "system_emissions", float(np.max(np.abs(system_period_emissions[:, 0] - period_emissions.sum(axis=1)))), "roundoff tolerance",
         bool(np.allclose(system_period_emissions[:, 0], period_emissions.sum(axis=1), rtol=1e-12, atol=0.01)),
         "System emission quantiles follow within-iteration Stage and year summation."),
    ]:
        validation_rows.append({"check_id": check_id, "scope": scope, "severity": "P0", "status": "PASS" if passed else "FAIL",
                                "observed": observed, "expected": expected, "message": message})
    system_comparison = [row for row in system_convergence if row["sample_size"] == 5000]
    system_convergence_pass = n_iterations != 10000 or (len(system_comparison) == 2 and all(
        abs(row["mean_relative_change_vs_final"]) <= 0.01 and abs(row["p2_5_relative_change_vs_final"]) <= 0.02
        and abs(row["p97_5_relative_change_vs_final"]) <= 0.02 for row in system_comparison))
    validation_rows.append({"check_id": "MC-SYSTEM-003", "scope": "system_convergence", "severity": "P0",
                            "status": "PASS" if system_convergence_pass else "FAIL", "observed": len(system_comparison),
                            "expected": "2 production comparisons", "message": "System 5000/10000 mean and tail convergence; smaller runs are diagnostic."})
    failures = [row for row in validation_rows if row["severity"] == "P0" and row["status"] == "FAIL"]
    elapsed = time.perf_counter() - started
    manifest = {
        "model": config["model_name"],
        "core_version": config["core_version"],
        "data_version": config["data_version"],
        "method_version": config["method_version"],
        "run_id": profile["run_id"],
        "profile": profile_name,
        "mode": "monte_carlo",
        "run_status": "failed_validation" if failures else "passed_uncertainty_validation",
        "n_iterations": n_iterations,
        "chunk_size": chunk_size,
        "workers": int(config["execution"]["workers"]),
        "backend": config["execution"]["backend"],
        "random_algorithm": config["random"]["algorithm"],
        "base_seed": int(config["random"]["base_seed"]),
        "sample_sha256": factors_hash,
        "effective_config_sha256": effective_hash,
        "elapsed_seconds": elapsed,
        "iterations_per_second_end_to_end": n_iterations / elapsed,
        "compile_diagnostics": model.compile_diagnostics,
        "row_counts": {
            "national_system_year_draws": system_draw_count,
            "national_system_year_summary": system_year_count,
            "national_system_period_summary": 1,
            "system_sensitivity_spearman": len(system_sensitivity),
            "system_convergence_checks": len(system_convergence),
            "uncertainty_definitions": len(definitions),
            "national_stage_year_draws": draw_rows_count,
            "national_stage_year_summary": national_rows,
            "national_stage_period_summary": period_rows,
            "province_stage_year_summary": province_rows,
            "process_summary": process_rows_count,
            "national_stage_year_carrier_summary": carrier_rows,
            "national_stage_year_emission_component_summary": component_rows,
            "convergence_diagnostics": convergence_count,
            "sensitivity_spearman": sensitivity_rows_count,
            "validation_checks": len(validation_rows),
            "blocking_failures": len(failures),
        },
        "scientific_rules": {
            "boiler_efficiency_absolute_bounds": efficiency_bounds,
            "all_stages_combined_within_iteration": True,
            "interval": {"name": "95% uncertainty interval", "percentiles": [2.5, 97.5], "type": "equal_tailed"},
            "one_sample_per_uncertainty_id_per_iteration": True,
            "deterministic_propagation_after_sampling": True,
            "wu_sectors_combined_within_iteration": True,
            "ordinary_normal_water_not_silently_clipped": True,
            "truncated_normal_energy_and_emission_factors": True,
            "structural_zero_remains_zero": True,
            "shared_deterministic_scientific_state": True,
        },
        "output_manifest_entries": len([path for path in output_dir.iterdir() if path.is_file()]) + 1,
    }
    _json(output_dir / "run_manifest.json", manifest)
    for array in arrays.values():
        array.flush()
        array._mmap.close()
    arrays.clear()
    del array
    resolved_work = work_dir.resolve()
    if resolved_work.parent != output_dir or resolved_work.name != ".work":
        raise DataContractError(f"Unsafe work-directory cleanup target: {resolved_work}")
    shutil.rmtree(resolved_work)
    manifest_entries = len(list(output_dir.iterdir()))
    if failures:
        raise ValidationGateError(f"Uncertainty run failed {len(failures)} blocking checks")
    return {
        **manifest,
        "output_dir": str(output_dir),
        "output_manifest_entries": manifest_entries,
    }
