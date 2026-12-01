"""Relative uncertainty multipliers used by the model kernels."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, replace
from pathlib import Path

from ..exceptions import DataContractError
from ..parameters import load_boiler_efficiency_bounds


HISTORICAL_REGISTRY_COUNTS = (27,)


@dataclass(frozen=True)
class UncertaintyDefinition:
    uncertainty_id: str
    distribution: str
    mean: float
    std: float
    lower: float | None
    upper: float | None


def load_registry(path: Path, *, expected_count: int | tuple[int, ...] = 27) -> list[UncertaintyDefinition]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"parameter", "distribution", "mean", "std", "lower", "upper"}
        if required - set(reader.fieldnames or []):
            raise DataContractError(f"Incomplete uncertainty table: {path}")
        rows = list(reader)
    optional = lambda value: None if value.strip() == "" else float(value)
    definitions = [UncertaintyDefinition(row["parameter"], row["distribution"], float(row["mean"]), float(row["std"]), optional(row["lower"]), optional(row["upper"])) for row in rows]
    counts = (expected_count,) if isinstance(expected_count, int) else expected_count
    if len(definitions) not in counts or len({row.uncertainty_id for row in definitions}) != len(definitions):
        raise DataContractError(f"Expected {expected_count} unique uncertainty parameters: {path}")
    for row in definitions:
        if row.distribution not in {"normal", "truncnorm"}:
            raise DataContractError(f"Unsupported distribution: {row.uncertainty_id}")
        if not math.isfinite(row.mean) or not math.isfinite(row.std) or row.mean != 1.0 or row.std < 0:
            raise DataContractError(f"Invalid multiplier: {row.uncertainty_id}")
        if any(value is not None and not math.isfinite(value) for value in (row.lower, row.upper)):
            raise DataContractError(f"Non-finite multiplier bound: {row.uncertainty_id}")
        if row.lower is not None and row.upper is not None and row.lower >= row.upper:
            raise DataContractError(f"Reversed multiplier bounds: {row.uncertainty_id}")
    return definitions


def bind_boiler_efficiency_bounds(definitions, baseline_minimum, baseline_maximum, bounds_path):
    """Bind a shared multiplier to absolute efficiency bounds before sampling."""
    bounds = load_boiler_efficiency_bounds(bounds_path)
    minimum, maximum = bounds["minimum"], bounds["maximum"]
    if not minimum <= baseline_minimum <= baseline_maximum <= maximum:
        raise DataContractError("Deterministic boiler efficiency is outside its bounds")
    targets = [row for row in definitions if row.uncertainty_id == "WU_IND_BOILER_EFF"]
    if len(targets) != 1 or targets[0].distribution != "truncnorm":
        raise DataContractError("Boiler efficiency requires one truncated-normal multiplier")
    original = targets[0]
    lower = max(minimum / baseline_minimum, original.lower if original.lower is not None else -math.inf)
    upper = min(maximum / baseline_maximum, original.upper if original.upper is not None else math.inf)
    if not lower < upper or not lower <= original.mean <= upper:
        raise DataContractError("No efficiency interval contains the deterministic multiplier")
    bounded = replace(original, lower=lower, upper=upper)
    effective = {**bounds, "baseline_minimum": baseline_minimum, "baseline_maximum": baseline_maximum,
                 "effective_multiplier_minimum": lower, "effective_multiplier_maximum": upper}
    return [bounded if row.uncertainty_id == bounded.uncertainty_id else row for row in definitions], effective
