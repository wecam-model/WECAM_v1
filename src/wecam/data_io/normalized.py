from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

from ..data.models import Activity, Component, EnergyShare, Parameter
from ..exceptions import DataContractError


def _float_or_none(value: str | None) -> float | None:
    if value is None or value.strip() == "":
        return None
    result = float(value)
    if not math.isfinite(result):
        raise DataContractError(f"Numeric value must be finite, got {value!r}")
    return result


def _year_or_none(value: str | None) -> int | None:
    if value is None or value.strip() == "":
        return None
    numeric = _float_or_none(value)
    if numeric != int(numeric):
        raise DataContractError(f"Year must be an integer, got {value!r}")
    return int(numeric)


def _read(path: Path, required_columns: set[str]):
    if not path.is_file():
        raise DataContractError(f"Required input table not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        observed = set(reader.fieldnames or [])
        missing = required_columns - observed
        if missing:
            raise DataContractError(
                f"Input table {path.name} lacks required columns: {', '.join(sorted(missing))}"
            )
        yield from reader


class NormalizedStore:
    """Read-only indexed view over the normalized CSV data contract."""

    def __init__(self, normalized_dir: Path):
        self.normalized_dir = normalized_dir.resolve()
        self.activities: list[Activity] = []
        self.components_by_activity: dict[str, dict[str, Component]] = defaultdict(dict)
        self.parameters: list[Parameter] = []
        self.shares_by_process_group: dict[tuple[str, str], list[EnergyShare]] = defaultdict(list)
        self._shares_by_context: dict[tuple[str, str, str, int | None], list[EnergyShare]] = defaultdict(list)
        self._annual_share_scopes: set[tuple[str, str, str]] = set()
        self._parameters_by_key: dict[tuple[str, str, str, int | None], list[Parameter]] = defaultdict(list)
        self._load()

    def _load(self) -> None:
        activity_keys = set()
        for row in _read(self.normalized_dir / "activity.csv", {"stage", "sector", "process_id", "province", "year", "activity_water_m3"}):
            key = (row["process_id"], row["province"], int(row["year"]))
            if key in activity_keys:
                raise DataContractError(f"Duplicate activity key: {key}")
            activity_keys.add(key)
            identifier = ":".join(map(str, key))
            self.activities.append(Activity(identifier, row["stage"], row["sector"], *key, _float_or_none(row["activity_water_m3"])))
        activity_ids = {row.activity_id for row in self.activities}
        for row in _read(self.normalized_dir / "activity_components.csv", {"process_id", "province", "year", "component_name", "component_water_m3"}):
            identifier = ":".join((row["process_id"], row["province"], str(int(row["year"]))))
            name = row["component_name"]
            if identifier not in activity_ids:
                raise DataContractError(f"Unknown activity key: {identifier}")
            if name in self.components_by_activity[identifier]:
                raise DataContractError(f"Duplicate component: {identifier}/{name}")
            self.components_by_activity[identifier][name] = Component(identifier + ":" + name, identifier, name, _float_or_none(row["component_water_m3"]))
        parameter_keys = set()
        for row in _read(self.normalized_dir / "parameter_values.csv", {"parameter_name", "process_id", "province", "year", "energy_carrier", "component", "value", "unit"}):
            year = _year_or_none(row["year"])
            key = (row["parameter_name"], row["process_id"], row["province"], year, row["energy_carrier"], row["component"])
            if key in parameter_keys:
                raise DataContractError(f"Duplicate parameter key: {key}")
            parameter_keys.add(key)
            identifier = "parameter:" + ":".join("" if value is None else str(value) for value in key)
            parameter = Parameter(identifier, row["parameter_name"], row["process_id"], row["province"], year, row["energy_carrier"], row["component"], _float_or_none(row["value"]), row["unit"])
            self.parameters.append(parameter)
            self._parameters_by_key[(parameter.name, parameter.process_id, parameter.province, parameter.year)].append(parameter)
        for row in _read(self.normalized_dir / "energy_shares.csv", {"process_id", "population_group", "energy_carrier", "energy_share"}):
            province, year = row.get("province", "").strip(), _year_or_none(row.get("year"))
            identifier = "share:" + ":".join((row["process_id"], row["population_group"], row["energy_carrier"], province, "" if year is None else str(year)))
            share = EnergyShare(identifier, row["process_id"], row["population_group"], row["energy_carrier"], float(row["energy_share"]), province, year)
            if not math.isfinite(share.share) or not 0 <= share.share <= 1:
                raise DataContractError(f"Energy share must be within [0, 1]: {identifier}")
            self.shares_by_process_group[(share.process_id, share.group)].append(share)
            context = (share.process_id, share.group, share.province, share.year)
            if any(existing.carrier == share.carrier for existing in self._shares_by_context[context]):
                raise DataContractError(f"Duplicate energy carrier: {context}/{share.carrier}")
            self._shares_by_context[context].append(share)
            if share.year is not None:
                self._annual_share_scopes.add((share.process_id, share.group, share.province))

    def components(self, activity: Activity) -> dict[str, Component]:
        return self.components_by_activity.get(activity.activity_id, {})

    def shares(
        self, process_id: str, group: str = "all", *, province: str = "", year: int | None = None
    ) -> list[EnergyShare]:
        """Resolve one complete allocation group; never concatenate years.

        v1 rows are explicitly national/static. v2 national/year rows are
        declared broadcasts. A gap in an annual series must not use static
        fallback. Each selected group must be complete and normalized.
        """
        candidates = [(province, year), ("", year), (province, None), ("", None)]
        annual_present = any((process_id, group, prov) in self._annual_share_scopes
                             for prov in {"", province})
        for prov, yr in dict.fromkeys(candidates):
            if annual_present and yr is None:
                continue
            rows = self._shares_by_context.get((process_id, group, prov, yr), [])
            if rows:
                if abs(sum(row.share for row in rows) - 1.0) > 1e-9:
                    raise DataContractError(f"Energy shares do not sum to one: {process_id}/{group}/{prov}/{yr}")
                return list(rows)
        if annual_present:
            raise DataContractError(f"Missing annual energy shares: {process_id}/{group}/{province}/{year}")
        return []

    def parameters_for(
        self,
        name: str,
        process_id: str,
        province: str,
        year: int,
        *,
        include_missing: bool = False,
    ) -> list[Parameter]:
        exact = self._parameters_by_key.get((name, process_id, province, year), [])
        fallback = self._parameters_by_key.get((name, process_id, province, None), [])
        rows = list(exact or fallback)
        return rows if include_missing else [row for row in rows if row.value is not None]

    def one_parameter(
        self,
        name: str,
        process_id: str,
        province: str,
        year: int,
        *,
        carrier: str = "",
        component: str = "",
        required: bool = True,
    ) -> Parameter | None:
        rows = self.parameters_for(name, process_id, province, year)
        if carrier:
            rows = [row for row in rows if row.carrier == carrier]
        if component:
            rows = [row for row in rows if row.component == component]
        if len(rows) == 1:
            return rows[0]
        if not rows and not required:
            return None
        qualifier = f", carrier={carrier}" if carrier else ""
        qualifier += f", component={component}" if component else ""
        raise DataContractError(
            f"Expected one parameter {name} for {process_id}/{province}/{year}{qualifier}; found {len(rows)}"
        )

    def grid_factor(self, province: str, year: int) -> Parameter:
        return self.one_parameter("grid_ef", "", province, year)  # type: ignore[return-value]

    def fuel_factor(self, carrier: str) -> Parameter:
        rows = [
            row for row in self._parameters_by_key.get(("fuel_emission_factor", "", "", None), [])
            if row.carrier == carrier and row.value is not None
        ]
        if len(rows) != 1:
            raise DataContractError(f"Expected one fuel factor for {carrier}; found {len(rows)}")
        return rows[0]
