"""Strict registration of BAU/NDC/CN crossed with REF/WS."""

from __future__ import annotations

from itertools import product

from wecam.exceptions import ConfigurationError
from .models import Scenario

ENERGY_PATHS = ("BAU", "NDC", "CN")
WATER_POLICIES = ("REF", "WS")
SCENARIOS = tuple(Scenario(f"{e}_{w}", e, w) for e, w in product(ENERGY_PATHS, WATER_POLICIES))
ALIASES = {"CN2060_REF": "CN_REF", "CN2060_WS": "CN_WS", "BAU_BAU": "BAU_REF",
           "NDC_BAU": "NDC_REF", "CN_BAU": "CN_REF", "CN2060_BAU": "CN_REF"}


def resolve_scenario(value: str) -> Scenario:
    if not isinstance(value, str):
        raise ConfigurationError("Scenario identity must be a string")
    identifier = ALIASES.get(value, value)
    for scenario in SCENARIOS:
        if identifier == scenario.scenario_id:
            return scenario
    raise ConfigurationError(f"Unknown scenario: {value}; expected {[s.scenario_id for s in SCENARIOS]}")
