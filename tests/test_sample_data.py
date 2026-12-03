"""Checks that the mock data files are complete and linked by license number."""

import json
from pathlib import Path
from typing import get_args

import pytest
from pydantic import ValidationError

from underwriting_pipeline.case_record import CreditTier

DATA_DIRECTORY = Path(__file__).resolve().parents[1] / "data"
EXPECTED_APPLICATION_IDS = [f"APP-{number:03d}" for number in range(1, 9)]


def load_json(file_name: str):
    return json.loads((DATA_DIRECTORY / file_name).read_text(encoding="utf-8"))


def normalize_vehicle(vehicle: str) -> str:
    return " ".join(vehicle.lower().split())


@pytest.fixture(scope="module")
def applications() -> list[dict]:
    return load_json("applications.json")


@pytest.fixture(scope="module")
def mock_sources() -> dict:
    return load_json("mock_sources.json")


@pytest.fixture(scope="module")
def credit_bureau() -> dict:
    return load_json("mock_credit_bureau.json")


def test_applications_are_app_001_to_app_008(applications):
    assert [application["application_id"] for application in applications] == (
        EXPECTED_APPLICATION_IDS
    )


def test_every_license_has_driving_record_claims_and_credit(
    applications, mock_sources, credit_bureau
):
    for application in applications:
        license_number = application["license_number"]
        assert license_number in mock_sources["driving_records"], license_number
        assert license_number in mock_sources["claims_history"], license_number
        assert license_number in credit_bureau, license_number


def test_every_non_empty_vehicle_has_a_rating(applications, mock_sources):
    ratings = mock_sources["vehicle_ratings"]
    for application in applications:
        vehicle = application["vehicle"]
        if vehicle and vehicle.strip():
            assert normalize_vehicle(vehicle) in ratings, application["application_id"]


def test_credit_tiers_are_valid(credit_bureau):
    valid_tiers = set(get_args(CreditTier))
    for license_number, entry in credit_bureau.items():
        assert entry["credit_tier"] in valid_tiers, license_number


def test_mock_sources_validate_against_case_record_models(mock_sources):
    # Imported here so the other data checks still run if these models change.
    from underwriting_pipeline.case_record import ClaimsHistory, DrivingRecord, VehicleRating

    checks = [
        ("driving_records", DrivingRecord),
        ("claims_history", ClaimsHistory),
        ("vehicle_ratings", VehicleRating),
    ]
    failures = []
    for section_name, model in checks:
        for key, entry in mock_sources[section_name].items():
            try:
                model.model_validate(entry)
            except ValidationError as error:
                failures.append(f"{section_name}[{key}]: {error}")

    assert not failures, "\n".join(failures)


def test_applications_have_no_expected_outcomes(applications):
    forbidden_words = ("expected", "outcome", "decision", "recommendation")
    for application in applications:
        for key in application:
            assert not any(word in key.lower() for word in forbidden_words), (
                f"{application['application_id']} has key '{key}'"
            )
