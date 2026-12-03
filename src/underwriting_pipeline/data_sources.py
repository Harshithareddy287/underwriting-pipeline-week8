"""External records for enrichment: driving record, claims history and vehicle rating.

Agents depend on the ``DataSources`` protocol (adapter pattern). ``JsonDataSources`` reads the
mock file ``data/mock_sources.json``, keyed by license number (driving, claims) and by the
normalized vehicle "<year> <make> <model>" (ratings). A real provider could replace it without
changing the agents.
"""

import json
from pathlib import Path
from typing import Protocol

from underwriting_pipeline.case_record import ClaimsHistory, DrivingRecord, VehicleRating

DEFAULT_SOURCES_PATH = Path(__file__).resolve().parents[2] / "data" / "mock_sources.json"


class SourceRecordNotFoundError(Exception):
    """Raised when a source has no record for a license number."""


class DataSources(Protocol):
    """The interface enrichment depends on. JsonDataSources and test fakes satisfy it."""

    def get_driving_record(self, license_number: str) -> DrivingRecord: ...

    def get_claims_history(self, license_number: str) -> ClaimsHistory: ...

    def get_vehicle_rating(
        self, year: int | None, make: str | None, model: str | None
    ) -> VehicleRating | None: ...


def normalize_vehicle(text: str) -> str:
    """Vehicle lookup key: lowercase, whitespace collapsed (e.g. " 2019  HONDA civic")."""
    return " ".join(text.lower().split())


class JsonDataSources:
    """DataSources backed by a JSON file (default: data/mock_sources.json), loaded once."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path is not None else DEFAULT_SOURCES_PATH
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self._driving_records: dict[str, dict] = data["driving_records"]
        self._claims_history: dict[str, dict] = data["claims_history"]
        self._vehicle_ratings: dict[str, dict] = {
            normalize_vehicle(key): rating for key, rating in data["vehicle_ratings"].items()
        }

    def get_driving_record(self, license_number: str) -> DrivingRecord:
        entry = self._lookup(self._driving_records, "driving record", license_number)
        return DrivingRecord.model_validate(entry)

    def get_claims_history(self, license_number: str) -> ClaimsHistory:
        entry = self._lookup(self._claims_history, "claims history", license_number)
        return ClaimsHistory.model_validate(entry)

    def get_vehicle_rating(
        self, year: int | None, make: str | None, model: str | None
    ) -> VehicleRating | None:
        """Rating for the vehicle, or None if it is unknown or any part is missing."""
        if year is None or make is None or model is None:
            return None
        entry = self._vehicle_ratings.get(normalize_vehicle(f"{year} {make} {model}"))
        return VehicleRating.model_validate(entry) if entry is not None else None

    @staticmethod
    def _lookup(records: dict[str, dict], record_type: str, license_number: str) -> dict:
        if license_number not in records:
            raise SourceRecordNotFoundError(
                f"No {record_type} for license number '{license_number}'"
            )
        return records[license_number]
