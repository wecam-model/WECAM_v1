"""Shared immutable-run naming contract."""

from __future__ import annotations

import re
from wecam.data_io.files import next_run_directory

from wecam.config import AppConfig
from wecam.exceptions import DataContractError


def make_run_id(config: AppConfig) -> str:
    requested = config.run.run_id
    if requested == "auto":
        return next_run_directory(config.output.root).name
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", requested):
        raise DataContractError(
            "run.run_id must be 'auto' or 1-128 portable characters: "
            "letters, numbers, dot, underscore, hyphen"
        )
    return requested
