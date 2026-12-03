"""Guards on the mock data files: complete, linked by license number, valid against the models."""

from typing import get_args

import pytest
from pydantic import ValidationError

from underwriting_pipeline.case_record import (
    ClaimsHistory,
    CreditTier,
    DrivingRecord,
    VehicleRating,
)

EXPECTED_APPLICATION_IDS = [f"APP-{number:03d}" for number in range(1, 9)]
LICENSE_SOURCES = ["driving_records", "claims_history", "credit_bureau"]
SECTION_MODELS = {
    "driving_records": DrivingRecord,
    "claims_history": ClaimsHistory,
    "vehicle_ratings": VehicleRating,
}
FORBIDDEN_KEY_WORDS = ("expected", "outcome", "decision", "recommendation")
VALID_CREDIT_TIERS = set(get_args(CreditTier))


def _normalize_vehicle(vehicle: str) -> str:
    return " ".join(vehicle.lower().split())


def _source_entries(source_name: str, mock_sources: dict, mock_credit_bureau: dict) -> dict:
    return {**mock_sources, "credit_bureau": mock_credit_bureau}[source_name]


def _licenses_missing_from(applications: list[dict], entries: dict) -> list[str]:
    return [
        application["license_number"]
        for application in applications
        if application["license_number"] not in entries
    ]


def _unrated_vehicles(applications: list[dict], ratings: dict) -> list[str]:
    return [
        application["application_id"]
        for application in applications
        if (application["vehicle"] or "").strip()
        and _normalize_vehicle(application["vehicle"]) not in ratings
    ]


def _invalid_credit_tiers(mock_credit_bureau: dict) -> dict[str, str]:
    return {
        license_number: entry["credit_tier"]
        for license_number, entry in mock_credit_bureau.items()
        if entry["credit_tier"] not in VALID_CREDIT_TIERS
    }


def _validation_failures(entries: dict, model) -> list[str]:
    failures = []
    for key, entry in entries.items():
        try:
            model.model_validate(entry)
        except ValidationError as error:
            failures.append(f"{key}: {error}")
    return failures


def _outcome_keys(applications: list[dict]) -> list[str]:
    return [
        f"{application['application_id']}.{key}"
        for application in applications
        for key in application
        if any(word in key.lower() for word in FORBIDDEN_KEY_WORDS)
    ]


# ---------- applications.json ----------


def test_sample_data_applications_file_lists_app_001_to_app_008(applications):
    application_ids = [application["application_id"] for application in applications]

    assert application_ids == EXPECTED_APPLICATION_IDS


def test_sample_data_applications_contain_no_expected_outcome_keys(applications):
    outcome_keys = _outcome_keys(applications)

    assert outcome_keys == []


# ---------- links by license number ----------


@pytest.mark.parametrize("source_name", LICENSE_SOURCES, ids=LICENSE_SOURCES)
def test_sample_data_every_license_has_entry_in_source(
    applications, mock_sources, mock_credit_bureau, source_name
):
    entries = _source_entries(source_name, mock_sources, mock_credit_bureau)

    missing = _licenses_missing_from(applications, entries)

    assert missing == []


def test_sample_data_every_non_empty_vehicle_has_rating(applications, mock_sources):
    unrated = _unrated_vehicles(applications, mock_sources["vehicle_ratings"])

    assert unrated == []


# ---------- validity against the models ----------


def test_sample_data_credit_bureau_tiers_are_valid_credit_tiers(mock_credit_bureau):
    invalid = _invalid_credit_tiers(mock_credit_bureau)

    assert invalid == {}


@pytest.mark.parametrize(
    ("section_name", "model"), SECTION_MODELS.items(), ids=list(SECTION_MODELS)
)
def test_sample_data_mock_source_entries_validate_against_model(mock_sources, section_name, model):
    failures = _validation_failures(mock_sources[section_name], model)

    assert failures == []
