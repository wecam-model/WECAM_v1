"""Single orchestration boundary shared by every WECAM_v1 entry point."""

from __future__ import annotations

from typing import Any

from wecam.config import AppConfig
from wecam.exceptions import PreflightError
from wecam.preflight import failed, run_preflight

from .deterministic import run_deterministic
from wecam.uncertainty.runner import run_uncertainty


def execute(config: AppConfig, *, resume: bool = False) -> dict[str, Any]:
    """Run preflight and dispatch the configured execution strategy."""

    failures = failed(run_preflight(config))
    if failures:
        details = "; ".join(f"{item.check_id}: {item.message}" for item in failures)
        raise PreflightError(f"Runtime preflight failed: {details}")
    if config.run.mode == "deterministic":
        return run_deterministic(config)
    return run_uncertainty(config, resume=resume)
