"""Read-only runtime preflight checks."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from wecam.config import AppConfig
from wecam.data.contracts import verify_data_package
from wecam.exceptions import DataContractError
from wecam.parameters import load_boiler_efficiency_bounds, load_model_parameters
from wecam.uncertainty.registry import HISTORICAL_REGISTRY_COUNTS, load_registry


@dataclass(frozen=True)
class PreflightCheck:
    check_id: str
    status: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def _has_payload(path: Path) -> bool:
    return path.is_dir() and any(
        item.is_file() and item.name.lower() != "readme.md" for item in path.rglob("*")
    )


def _region_set_message(config: AppConfig) -> tuple[str, str]:
    provinces_path = config.data.schema_root / "provinces.csv"
    region_sets_path = config.data.schema_root / "region_sets.csv"
    try:
        with provinces_path.open("r", encoding="utf-8-sig", newline="") as handle:
            provinces = {
                row["province"]
                for row in csv.DictReader(handle)
                if row.get("included", "").lower() == "true"
            }
        with region_sets_path.open("r", encoding="utf-8-sig", newline="") as handle:
            selected = {
                row["province"]
                for row in csv.DictReader(handle)
                if row.get("region_set") == config.domain.region_set
                and row.get("included", "").lower() == "true"
            }
    except (OSError, KeyError) as exc:
        return "FAIL", f"region-set registry could not be read: {exc}"
    if not selected:
        return "FAIL", f"unknown or empty region_set={config.domain.region_set}"
    unknown = selected - provinces
    if unknown:
        return "FAIL", f"unknown provinces in region_set: {', '.join(sorted(unknown))}"
    return "PASS", f"region_set={config.domain.region_set}; provinces={len(selected)}"


def run_preflight(config: AppConfig) -> list[PreflightCheck]:
    """Check runtime prerequisites without creating or changing files."""

    payload_available = _has_payload(config.data.root)
    try:
        package = verify_data_package(
            config.data.root, config.data.dataset_id, config.data.version
        )
        package_status = "PASS"
        package_message = (
            f"{package.verified_files} input files found for {package.dataset_id} {package.version}"
        )
    except DataContractError as exc:
        package_status = "FAIL"
        package_message = str(exc)
    try:
        _constants, model_parameters = load_model_parameters(config.parameters.model_registry)
        load_boiler_efficiency_bounds(config.parameters.model_registry.parent / "physical_bounds.json")
        parameter_status = "PASS"
        parameter_message = f"{len(model_parameters)} active model parameters"
    except DataContractError as exc:
        parameter_status = "FAIL"
        parameter_message = str(exc)
    required_schema = {"processes.csv", "provinces.csv", "region_sets.csv"}
    observed_schema = {
        path.name for path in config.data.schema_root.iterdir() if path.is_file()
    } if config.data.schema_root.is_dir() else set()
    missing_schema = required_schema - observed_schema
    region_set_status, region_set_message = _region_set_message(config)
    checks = [
        PreflightCheck(
            "project.root",
            "PASS" if (config.project_root / "pyproject.toml").is_file() else "FAIL",
            f"project_root={config.project_root}",
        ),
        PreflightCheck(
            "data.schema_root",
            "PASS" if not missing_schema else "FAIL",
            (
                f"all {len(required_schema)} schema resources available"
                if not missing_schema
                else f"missing schema resources: {', '.join(sorted(missing_schema))}"
            ),
        ),
        PreflightCheck("data.region_set", region_set_status, region_set_message),
        PreflightCheck(
            "data.production_payload",
            "PASS" if payload_available else "FAIL",
            (
                f"production dataset available at {config.data.root}"
                if payload_available
                else f"no required research data files found at {config.data.root}"
            ),
        ),
        PreflightCheck("data.package_integrity", package_status, package_message),
        PreflightCheck(
            "parameters.model_registry",
            parameter_status,
            parameter_message,
        ),
    ]
    if config.run.mode == "monte_carlo":
        try:
            uncertainty = load_registry(config.parameters.uncertainty_registry, expected_count=HISTORICAL_REGISTRY_COUNTS)
            uncertainty_status = "PASS"
            uncertainty_message = f"{len(uncertainty)} active uncertainty parameters"
        except DataContractError as exc:
            uncertainty_status = "FAIL"
            uncertainty_message = str(exc)
        checks.append(
            PreflightCheck(
                "parameters.uncertainty_registry",
                uncertainty_status,
                uncertainty_message,
            )
        )
    output_parent = config.output.root
    while not output_parent.exists() and output_parent != output_parent.parent:
        output_parent = output_parent.parent
    checks.append(
        PreflightCheck(
            "output.parent",
            "PASS" if output_parent.is_dir() else "FAIL",
            f"output_parent={output_parent}",
        )
    )
    return checks


def failed(checks: Iterable[PreflightCheck]) -> list[PreflightCheck]:
    return [check for check in checks if check.status != "PASS"]
