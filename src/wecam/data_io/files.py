"""File readers and result-directory utilities shared by model runners."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

from wecam.exceptions import DataContractError


FUTURE_INPUTS = (
    "province_year.csv", "grid.csv", "heat_mix.csv", "manufacturing_water.csv",
    "manufacturing_parameters.json", "manufacturing_deployment.csv",
    "service_parameters.csv", "policy_anchors.csv", "terminal_inputs.csv",
)


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest().upper()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def csv_path(path: Path) -> Path:
    """Accept a plain CSV or its losslessly compressed .csv.gz counterpart."""
    if path.is_file():
        return path
    compressed = path.with_name(path.name + ".gz")
    if path.suffix == ".csv" and compressed.is_file():
        return compressed
    return path


def read_csv_rows(path: Path):
    resolved = csv_path(path)
    if not resolved.is_file():
        raise DataContractError(f"Input file not found: {resolved}")
    opener = gzip.open if resolved.suffix == ".gz" else Path.open
    with opener(resolved, "rt", encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def require_files(root: Path, names: Iterable[str]) -> int:
    names = tuple(names)
    missing = [name for name in names if not csv_path(root / name).is_file()]
    if missing:
        listing = "\n  ".join(str(root / name) for name in missing)
        raise DataContractError(f"Required input files are missing:\n  {listing}")
    return len(names)


def next_run_directory(base: Path) -> Path:
    """Choose a new sequential run name without overwriting previous results."""
    numbers = [
        int(match.group(1))
        for path in base.glob("run_*")
        if (match := re.fullmatch(r"run_(\d+)", path.name))
    ]
    return base / f"run_{max(numbers, default=0) + 1:03d}"


def find_result_directory(path: Path, required: Iterable[str]) -> Path:
    """Resolve an explicit completed run or the last completed numbered run."""
    required = tuple(required)
    if (path / "run_manifest.json").is_file():
        require_files(path, required)
        return path
    candidates = []
    for candidate in path.glob("run_*"):
        match = re.fullmatch(r"run_(\d+)", candidate.name)
        if candidate.is_dir() and match:
            candidates.append((int(match.group(1)), candidate))
    for _, candidate in sorted(candidates, reverse=True):
        if (candidate / "run_manifest.json").is_file():
            try:
                require_files(candidate, required)
                record = json.loads((candidate / "run_manifest.json").read_text(encoding="utf-8"))
            except (DataContractError, OSError, ValueError):
                continue
            if record.get("status") == "calculation_passed":
                return candidate
    raise DataContractError(f"No completed simulation was found in {path}. Run the preceding calculation first.")
