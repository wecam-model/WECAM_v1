"""Immutable scenario identities; scientific assumptions live in inputs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from wecam.exceptions import ConfigurationError


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    energy_path: str
    water_policy: str


@dataclass(frozen=True)
class Experiment:
    project_root: Path
    config_path: Path
    profile: str
    source_root: Path
    history_root: Path
    input_root: Path
    schema_root: Path
    output_root: Path
    start_year: int
    end_year: int
    scenarios: tuple[Scenario, ...]
    mode: str = "deterministic"
    iterations: int = 256
    seed: int = 42
    chunk_size: int = 8


def safe_child(root: Path, relative: str) -> Path:
    """Constrain all generated targets to the selected project tree."""
    from pathlib import PureWindowsPath

    if not isinstance(relative, str) or not relative or Path(relative).is_absolute() or PureWindowsPath(relative).anchor:
        raise ConfigurationError(f"Expected a project-relative path: {relative}")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or path == root.resolve():
        raise ConfigurationError(f"Path escapes project or targets its root: {relative}")
    return path
