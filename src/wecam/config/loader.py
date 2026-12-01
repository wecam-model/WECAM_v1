"""Strict YAML configuration loader for the public model interface."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path, PureWindowsPath
from typing import Any, Mapping

import yaml

from wecam.exceptions import ConfigurationError


@dataclass(frozen=True)
class ModelConfig:
    name: str
    version: str


@dataclass(frozen=True)
class DomainConfig:
    region_set: str
    start_year: int
    end_year: int


@dataclass(frozen=True)
class RunConfig:
    mode: str
    scenario: str
    workers: int
    run_id: str


@dataclass(frozen=True)
class MonteCarloConfig:
    iterations: int
    seed: int
    chunk_size: int


@dataclass(frozen=True)
class DataConfig:
    dataset_id: str
    version: str
    root: Path
    schema_root: Path


@dataclass(frozen=True)
class ParametersConfig:
    model_registry: Path
    uncertainty_registry: Path


@dataclass(frozen=True)
class OutputConfig:
    root: Path
    format: str
    overwrite: bool


@dataclass(frozen=True)
class LoggingConfig:
    level: str
    structured: bool


@dataclass(frozen=True)
class AppConfig:
    model: ModelConfig
    domain: DomainConfig
    run: RunConfig
    monte_carlo: MonteCarloConfig
    data: DataConfig
    parameters: ParametersConfig
    output: OutputConfig
    logging: LoggingConfig
    config_path: Path
    overlay_paths: tuple[Path, ...]
    project_root: Path

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable effective configuration."""

        return _stringify_paths(asdict(self))


TOP_LEVEL = {
    "analysis",
    "include_attribution",
    "model",
    "domain",
    "run",
    "monte_carlo",
    "data",
    "parameters",
    "output",
    "logging",
}


def _stringify_paths(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _stringify_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_stringify_paths(item) for item in value]
    if isinstance(value, tuple):
        return [_stringify_paths(item) for item in value]
    return value


def _mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigurationError(f"'{field}' must be a YAML mapping.")
    return value


def _require_keys(section: Mapping[str, Any], field: str, allowed: set[str]) -> None:
    missing = allowed - set(section)
    extra = set(section) - allowed
    problems: list[str] = []
    if missing:
        problems.append(f"missing: {', '.join(sorted(missing))}")
    if extra:
        problems.append(f"unknown: {', '.join(sorted(extra))}")
    if problems:
        raise ConfigurationError(f"Invalid '{field}' keys ({'; '.join(problems)}).")


def _text(section: Mapping[str, Any], key: str, field: str) -> str:
    value = section[key]
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"'{field}.{key}' must be a non-empty string.")
    return value.strip()


def _integer(section: Mapping[str, Any], key: str, field: str, minimum: int | None = None) -> int:
    value = section[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigurationError(f"'{field}.{key}' must be an integer.")
    if minimum is not None and value < minimum:
        raise ConfigurationError(f"'{field}.{key}' must be >= {minimum}.")
    return value


def _boolean(section: Mapping[str, Any], key: str, field: str) -> bool:
    value = section[key]
    if not isinstance(value, bool):
        raise ConfigurationError(f"'{field}.{key}' must be true or false.")
    return value


def _project_root(config_path: Path, explicit_root: Path | None) -> Path:
    if explicit_root is not None:
        root = explicit_root.expanduser().resolve()
        if not (root / "pyproject.toml").is_file():
            raise ConfigurationError(f"Project root has no pyproject.toml: {root}")
        return root
    for parent in (config_path.parent, *config_path.parents):
        if (parent / "pyproject.toml").is_file():
            return parent.resolve()
    raise ConfigurationError(
        f"Could not find the WECAM_v1 project root above configuration: {config_path}"
    )


def _portable_path(raw_value: str, field: str, root: Path) -> Path:
    raw = raw_value.strip()
    candidate = Path(raw)
    if candidate.is_absolute() or PureWindowsPath(raw).is_absolute() or raw.startswith("~"):
        raise ConfigurationError(
            f"'{field}' must be a portable path relative to the project root, not: {raw}"
        )
    resolved = (root / candidate).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ConfigurationError(f"'{field}' escapes the project root: {raw}") from exc
    return resolved


def _read_yaml(path: Path) -> Mapping[str, Any]:
    if not path.is_file():
        raise ConfigurationError(f"Configuration file not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            return _mapping(yaml.safe_load(handle), str(path))
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid YAML in {path}: {exc}") from exc


def _deep_merge(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(
    path: str | Path,
    project_root: str | Path | None = None,
    overlays: tuple[str | Path, ...] = (),
) -> AppConfig:
    """Load a base YAML plus optional partial overlays, then validate once."""

    config_path = Path(path).expanduser().resolve()
    root = _project_root(config_path, Path(project_root) if project_root else None)
    raw: Mapping[str, Any] = _read_yaml(config_path)
    overlay_paths: list[Path] = []
    for overlay in overlays:
        overlay_path = Path(overlay).expanduser()
        if not overlay_path.is_absolute():
            overlay_path = root / overlay_path
        overlay_path = overlay_path.resolve()
        raw = _deep_merge(raw, _read_yaml(overlay_path))
        overlay_paths.append(overlay_path)
    _require_keys(raw, "configuration", TOP_LEVEL)
    if raw["analysis"] not in {"historical", "historical_mc", "future", "future_mc", "attribution"}:
        raise ConfigurationError("Unknown analysis mode")
    if not isinstance(raw["include_attribution"], bool):
        raise ConfigurationError("include_attribution must be a Boolean")

    model = _mapping(raw["model"], "model")
    _require_keys(model, "model", {"name", "version"})
    model_config = ModelConfig(_text(model, "name", "model"), _text(model, "version", "model"))
    if model_config.name != "WECAM_v1":
        raise ConfigurationError("'model.name' must be 'WECAM_v1'.")

    domain = _mapping(raw["domain"], "domain")
    _require_keys(domain, "domain", {"region_set", "start_year", "end_year"})
    domain_config = DomainConfig(
        _text(domain, "region_set", "domain"),
        _integer(domain, "start_year", "domain"),
        _integer(domain, "end_year", "domain"),
    )
    if domain_config.start_year > domain_config.end_year:
        raise ConfigurationError("'domain.start_year' cannot be later than 'domain.end_year'.")

    run = dict(_mapping(raw["run"], "run"))
    run.setdefault("mode", "monte_carlo" if raw["analysis"] == "historical_mc" else "deterministic")
    run.setdefault("scenario", "historical_uncertainty" if run["mode"] == "monte_carlo" else "historical")
    _require_keys(run, "run", {"mode", "scenario", "workers", "run_id"})
    run_config = RunConfig(
        _text(run, "mode", "run"),
        _text(run, "scenario", "run"),
        _integer(run, "workers", "run", 1),
        _text(run, "run_id", "run"),
    )
    if run_config.mode not in {"deterministic", "monte_carlo"}:
        raise ConfigurationError("'run.mode' must be 'deterministic' or 'monte_carlo'.")
    if run_config.workers > 4:
        raise ConfigurationError(
            "'run.workers' must be <= 4 because each Monte Carlo worker holds one "
            "vectorized process chunk in memory."
        )

    mc = _mapping(raw["monte_carlo"], "monte_carlo")
    _require_keys(mc, "monte_carlo", {"iterations", "seed", "chunk_size"})
    mc_config = MonteCarloConfig(
        _integer(mc, "iterations", "monte_carlo", 1),
        _integer(mc, "seed", "monte_carlo", 0),
        _integer(mc, "chunk_size", "monte_carlo", 1),
    )
    if mc_config.chunk_size > mc_config.iterations:
        raise ConfigurationError("'monte_carlo.chunk_size' cannot exceed 'iterations'.")

    data = _mapping(raw["data"], "data")
    _require_keys(data, "data", {"dataset_id", "version", "root", "schema_root"})
    dataset_id = _text(data, "dataset_id", "data")
    if dataset_id != "WECAM_v1-data":
        raise ConfigurationError("data.dataset_id must identify the historical dataset")
    data_config = DataConfig(
        dataset_id,
        _text(data, "version", "data"),
        _portable_path(_text(data, "root", "data"), "data.root", root),
        _portable_path(_text(data, "schema_root", "data"), "data.schema_root", root),
    )

    parameters = _mapping(raw["parameters"], "parameters")
    _require_keys(parameters, "parameters", {"model_registry", "uncertainty_registry"})
    parameter_config = ParametersConfig(
        _portable_path(
            _text(parameters, "model_registry", "parameters"),
            "parameters.model_registry",
            root,
        ),
        _portable_path(
            _text(parameters, "uncertainty_registry", "parameters"),
            "parameters.uncertainty_registry",
            root,
        ),
    )

    output = _mapping(raw["output"], "output")
    _require_keys(output, "output", {"root", "format", "overwrite"})
    output_format = _text(output, "format", "output")
    if output_format != "csv":
        raise ConfigurationError("'output.format' must be 'csv' in this model version.")
    output_config = OutputConfig(
        _portable_path(_text(output, "root", "output"), "output.root", root),
        output_format,
        _boolean(output, "overwrite", "output"),
    )
    if output_config.overwrite:
        raise ConfigurationError("'output.overwrite' must remain false for immutable research runs.")

    logging_section = _mapping(raw["logging"], "logging")
    _require_keys(logging_section, "logging", {"level", "structured"})
    level = _text(logging_section, "level", "logging").upper()
    if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise ConfigurationError("'logging.level' is not a supported Python log level.")
    logging_config = LoggingConfig(level, _boolean(logging_section, "structured", "logging"))

    return AppConfig(
        model_config,
        domain_config,
        run_config,
        mc_config,
        data_config,
        parameter_config,
        output_config,
        logging_config,
        config_path,
        tuple(overlay_paths),
        root,
    )
