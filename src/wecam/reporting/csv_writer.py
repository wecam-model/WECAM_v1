from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable


EXCLUDED_OUTPUT_COLUMNS = frozenset({
    "emission_id", "energy_id", "method_version", "quality_status", "notes",
    "scientific_status", "interval_type", "interpretation",
    "formula_id", "parameter_ids",
})


def output_columns(columns: Iterable[str]) -> list[str]:
    """Select public result columns without changing in-memory records."""
    return [column for column in columns if column not in EXCLUDED_OUTPUT_COLUMNS]


def write_rows(path: Path, rows: Iterable[dict[str, Any]], columns: list[str]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = output_columns(columns)
    count = 0
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})
            count += 1
    return count

