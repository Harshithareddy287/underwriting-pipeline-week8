"""Unit tests for JsonDataSources (the mock driving, claims and vehicle-rating adapter)."""

import json

import pytest

from underwriting_pipeline.case_record import ClaimsHistory, DrivingRecord, VehicleRating
from underwriting_pipeline.data_sources import JsonDataSources, SourceRecordNotFoundError

# A license that exists only in this file, so a hit proves the custom path was read.
TEST_LICENSE = "ZZ-TEST0001"
UNKNOWN_LICENSE = "ZZ-UNKNOWN99"

SAMPLE_SOURCES = {
    "driving_records": {
        TEST_LICENSE: {"violations": 1, "at_fault_accidents": 2, "dui_count": 1},
    },
    "claims_history": {
        TEST_LICENSE: {"claims_count": 2, "total_paid": 7300.5},
    },
    "vehicle_ratings": {
        "2019 honda civic": {"safety_rating": 4, "theft_risk": "high"},
    },
}

EXPECTED_DRIVING_RECORD = DrivingRecord(violations=1, at_fault_accidents=2, dui_count=1)
EXPECTED_CLAIMS_HISTORY = ClaimsHistory(claims_count=2, total_paid=7300.5)
EXPECTED_VEHICLE_RATING = VehicleRating(safety_rating=4, theft_risk="high")

# APP-003's license in data/mock_sources.json: non-zero values, so a default-path hit is
# distinguishable from an all-zero record.
DEFAULT_FILE_LICENSE = "TX-D1000003"
DEFAULT_FILE_DRIVING_RECORD = DrivingRecord(violations=2, at_fault_accidents=2, dui_count=1)

VEHICLE_SPELLINGS = [
    ("upper_case_make", (2019, "HONDA", "civic")),
    ("extra_whitespace", (2019, "  honda ", " civic  ")),
]

VEHICLES_WITH_A_NONE_PART = [
    ("year_none", (None, "honda", "civic")),
    ("make_none", (2019, None, "civic")),
    ("model_none", (2019, "honda", None)),
]


@pytest.fixture
def json_sources(tmp_path) -> JsonDataSources:
    path = tmp_path / "sources.json"
    path.write_text(json.dumps(SAMPLE_SOURCES), encoding="utf-8")
    return JsonDataSources(path)


# ---------- JsonDataSources: file location ----------


def test_json_data_sources_default_path_reads_mock_sources_file():
    sources = JsonDataSources()

    driving_record = sources.get_driving_record(DEFAULT_FILE_LICENSE)

    assert driving_record == DEFAULT_FILE_DRIVING_RECORD


def test_json_data_sources_custom_path_reads_that_file(json_sources):
    driving_record = json_sources.get_driving_record(TEST_LICENSE)

    assert driving_record == EXPECTED_DRIVING_RECORD


# ---------- JsonDataSources: license lookups ----------


def test_json_data_sources_known_license_returns_claims_history(json_sources):
    claims_history = json_sources.get_claims_history(TEST_LICENSE)

    assert claims_history == EXPECTED_CLAIMS_HISTORY


def test_json_data_sources_unknown_license_driving_record_raises_not_found(json_sources):
    with pytest.raises(SourceRecordNotFoundError, match=UNKNOWN_LICENSE):
        json_sources.get_driving_record(UNKNOWN_LICENSE)


def test_json_data_sources_unknown_license_claims_history_raises_not_found(json_sources):
    with pytest.raises(SourceRecordNotFoundError, match=UNKNOWN_LICENSE):
        json_sources.get_claims_history(UNKNOWN_LICENSE)


# ---------- JsonDataSources: vehicle lookups ----------


def test_json_data_sources_known_vehicle_returns_vehicle_rating(json_sources):
    vehicle_rating = json_sources.get_vehicle_rating(2019, "honda", "civic")

    assert vehicle_rating == EXPECTED_VEHICLE_RATING


@pytest.mark.parametrize(
    "vehicle",
    [vehicle for _, vehicle in VEHICLE_SPELLINGS],
    ids=[case_id for case_id, _ in VEHICLE_SPELLINGS],
)
def test_json_data_sources_vehicle_case_or_spacing_differs_returns_vehicle_rating(
    json_sources, vehicle
):
    vehicle_rating = json_sources.get_vehicle_rating(*vehicle)

    assert vehicle_rating == EXPECTED_VEHICLE_RATING


def test_json_data_sources_unknown_vehicle_returns_none(json_sources):
    vehicle_rating = json_sources.get_vehicle_rating(1999, "acme", "roadster")

    assert vehicle_rating is None


@pytest.mark.parametrize(
    "vehicle",
    [vehicle for _, vehicle in VEHICLES_WITH_A_NONE_PART],
    ids=[case_id for case_id, _ in VEHICLES_WITH_A_NONE_PART],
)
def test_json_data_sources_vehicle_part_is_none_returns_none(json_sources, vehicle):
    vehicle_rating = json_sources.get_vehicle_rating(*vehicle)

    assert vehicle_rating is None
