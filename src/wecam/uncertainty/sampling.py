from __future__ import annotations

import hashlib
from statistics import NormalDist

import numpy as np

from ..exceptions import DataContractError
from .registry import UncertaintyDefinition


def _stream_entropy(base_seed: int, uncertainty_id: str) -> list[int]:
    digest = hashlib.sha256(uncertainty_id.encode("utf-8")).digest()
    return [int(base_seed), int.from_bytes(digest[:4], "little"), int.from_bytes(digest[4:8], "little")]


def _truncated_normal(
    rng: np.random.Generator,
    n: int,
    mean: float,
    std: float,
    lower: float | None,
    upper: float | None,
) -> np.ndarray:
    if std == 0:
        if (lower is not None and mean < lower) or (upper is not None and mean > upper):
            raise DataContractError("Zero-variance anchor lies outside truncated-normal bounds")
        return np.full(n, mean, dtype=np.float64)
    normal = NormalDist(mean, std)
    lower_probability = 0.0 if lower is None else normal.cdf(lower)
    upper_probability = 1.0 if upper is None else normal.cdf(upper)
    if not 0.0 <= lower_probability < upper_probability <= 1.0:
        raise DataContractError("Invalid truncated-normal bounds")
    probabilities = lower_probability + rng.random(n) * (upper_probability - lower_probability)
    epsilon = np.finfo(np.float64).eps
    probabilities = np.clip(probabilities, epsilon, 1.0 - epsilon)
    return np.fromiter((normal.inv_cdf(float(value)) for value in probabilities), dtype=np.float64, count=n)


def sample_factors(
    definitions: list[UncertaintyDefinition],
    n_iterations: int,
    base_seed: int,
    *,
    zero_variance: bool = False,
) -> tuple[np.ndarray, dict[str, int]]:
    if n_iterations <= 0:
        raise DataContractError("n_iterations must be positive")
    values = np.empty((n_iterations, len(definitions)), dtype=np.float64)
    index = {row.uncertainty_id: column for column, row in enumerate(definitions)}
    for column, row in enumerate(definitions):
        if zero_variance:
            draws = np.full(n_iterations, row.mean, dtype=np.float64)
        else:
            seed_sequence = np.random.SeedSequence(_stream_entropy(base_seed, row.uncertainty_id))
            rng = np.random.Generator(np.random.PCG64DXSM(seed_sequence))
            if row.distribution == "normal":
                draws = rng.normal(row.mean, row.std, n_iterations)
            else:
                draws = _truncated_normal(rng, n_iterations, row.mean, row.std, row.lower, row.upper)
        if not np.all(np.isfinite(draws)):
            raise DataContractError(f"Non-finite draw: {row.uncertainty_id}")
        if row.lower is not None and np.any(draws < row.lower):
            raise DataContractError(
                f"Draw below registered lower bound for {row.uncertainty_id}; ordinary-normal values are not clipped"
            )
        if row.upper is not None and np.any(draws > row.upper):
            raise DataContractError(f"Draw above registered upper bound: {row.uncertainty_id}")
        values[:, column] = draws
    return values, index


def sample_sha256(values: np.ndarray) -> str:
    canonical = np.ascontiguousarray(values, dtype="<f8")
    return hashlib.sha256(canonical.tobytes()).hexdigest()
