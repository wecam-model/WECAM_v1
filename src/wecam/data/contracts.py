"""Required files and identifiers for the historical input dataset."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from wecam.exceptions import DataContractError
from wecam.data_io.files import require_files, sha256_file


REQUIRED_TABLES = {
    "activity.csv", "activity_components.csv", "energy_shares.csv", "parameter_values.csv",
}


@dataclass(frozen=True)
class DataPackageVerification:
    dataset_id: str
    version: str
    verified_files: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def verify_data_package(root: Path, expected_id: str, expected_version: str) -> DataPackageVerification:
    root = root.resolve()
    count = require_files(root, ["dataset.json", *sorted(REQUIRED_TABLES)])
    try:
        metadata = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DataContractError(f"Invalid dataset metadata: {root / 'dataset.json'}") from exc
    if metadata.get("dataset_id") != expected_id or metadata.get("version") != expected_version:
        raise DataContractError(
            f"Dataset identifiers do not match the configuration: expected {expected_id} {expected_version}; "
            f"found {metadata.get('dataset_id')} {metadata.get('version')}"
        )
    return DataPackageVerification(
        expected_id, expected_version, count,
    )


def csv_header(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        try:
            return next(csv.reader(handle))
        except StopIteration as exc:
            raise DataContractError(f"CSV file is empty: {path}") from exc
