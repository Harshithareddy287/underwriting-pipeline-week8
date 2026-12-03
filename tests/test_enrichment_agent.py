"""Unit tests for enrichment_agent (FakeLLMClient and a fake DataSources, no real API)."""

import json
from contextlib import suppress

import pytest

from underwriting_pipeline.agents.enrichment_agent import RiskFlags, enrichment_agent
from underwriting_pipeline.case_record import (
    Applicant,
    ClaimsHistory,
    DrivingRecord,
    VehicleRating,
)
from underwriting_pipeline.data_sources import SourceRecordNotFoundError
from underwriting_pipeline.llm_client import LLMResponseError

LICENSE_NUMBER = "TX-D1000001"

APPLICANT = Applicant(
    full_name="Jane Doe",
    license_number=LICENSE_NUMBER,
    license_state="TX",
    years_licensed=20,
    vehicle_year=2019,
    vehicle_make="Honda",
    vehicle_model="Civic",
    annual_mileage=12000,
    coverage_requested="full",
)

CLEAN_DRIVING_RECORD = DrivingRecord(violations=0, at_fault_accidents=0, dui_count=0)
DUI_DRIVING_RECORD = DrivingRecord(violations=2, at_fault_accidents=2, dui_count=1)
SOURCE_DRIVING_RECORD = DrivingRecord(violations=3, at_fault_accidents=1, dui_count=0)
SOURCE_CLAIMS_HISTORY = ClaimsHistory(claims_count=2, total_paid=7300.5)
SOURCE_VEHICLE_RATING = VehicleRating(safety_rating=2, theft_risk="high")

ALLOWED_FLAGS = [
    "dui",
    "at_fault_accident",
    "multiple_at_fault_accidents",
    "moving_violation",
    "frequent_claims",
    "high_claims_paid",
    "high_theft_vehicle",
    "low_safety_rating",
    "unknown_vehicle",
]

PASSED_THROUGH_FLAGS = [
    ("no_flags", []),
    ("one_flag", ["moving_violation"]),
]

# Values from SOURCE_* that must reach the LLM, so it reasons over the real records.
RECORD_VALUES_IN_PROMPT = [
    ("violations", '"violations": 3'),
    ("at_fault_accidents", '"at_fault_accidents": 1'),
    ("dui_count", '"dui_count": 0'),
    ("claims_count", '"claims_count": 2'),
    ("total_paid", "7300.5"),
    ("safety_rating", '"safety_rating": 2'),
    ("theft_risk", '"theft_risk": "high"'),
]

# APP-003's license in data/mock_sources.json: non-zero, so a hit proves the file was read.
DEFAULT_FILE_LICENSE = "TX-D1000003"
DEFAULT_FILE_DRIVING_RECORD = DrivingRecord(violations=2, at_fault_accidents=2, dui_count=1)


class _FakeDataSources:
    """In-memory DataSources and spy: returns fixed records and records every lookup."""

    def __init__(
        self,
        driving_record: DrivingRecord = CLEAN_DRIVING_RECORD,
        claims_history: ClaimsHistory = SOURCE_CLAIMS_HISTORY,
        vehicle_rating: VehicleRating | None = SOURCE_VEHICLE_RATING,
        known_licenses: tuple[str, ...] = (LICENSE_NUMBER,),
    ) -> None:
        self.driving_record = driving_record
        self.claims_history = claims_history
        self.vehicle_rating = vehicle_rating
        self.known_licenses = known_licenses
        self.calls: list[tuple] = []

    def _check_license(self, license_number: str) -> None:
        if license_number not in self.known_licenses:
            raise SourceRecordNotFoundError(f"No record for license {license_number}")

    def get_driving_record(self, license_number: str) -> DrivingRecord:
        self.calls.append(("get_driving_record", license_number))
        self._check_license(license_number)
        return self.driving_record

    def get_claims_history(self, license_number: str) -> ClaimsHistory:
        self.calls.append(("get_claims_history", license_number))
        self._check_license(license_number)
        return self.claims_history

    def get_vehicle_rating(self, year, make, model) -> VehicleRating | None:
        self.calls.append(("get_vehicle_rating", year, make, model))
        return self.vehicle_rating


class _ExplodingLLM:
    def complete(self, **_):
        raise AssertionError("LLM must not be called")


class _TimingOutLLM:
    def complete(self, **_):
        raise TimeoutError("foundry request timed out")


def _llm_returning(fake_llm, flags: list[str]):
    return fake_llm({"enrichment_agent": json.dumps({"risk_flags": flags})})


def _applicant_without_license() -> Applicant:
    return APPLICANT.model_copy(update={"license_number": None})


# ---------- enrichment_agent: records from sources ----------


def test_enrichment_agent_driving_record_is_copied_from_sources(fake_llm):
    sources = _FakeDataSources(driving_record=SOURCE_DRIVING_RECORD)

    enrichment = enrichment_agent(APPLICANT, llm=_llm_returning(fake_llm, []), sources=sources)

    assert enrichment.driving_record == SOURCE_DRIVING_RECORD


def test_enrichment_agent_claims_history_is_copied_from_sources(fake_llm):
    sources = _FakeDataSources()

    enrichment = enrichment_agent(APPLICANT, llm=_llm_returning(fake_llm, []), sources=sources)

    assert enrichment.claims_history == SOURCE_CLAIMS_HISTORY


def test_enrichment_agent_vehicle_rating_is_copied_from_sources(fake_llm):
    sources = _FakeDataSources()

    enrichment = enrichment_agent(APPLICANT, llm=_llm_returning(fake_llm, []), sources=sources)

    assert enrichment.vehicle_rating == SOURCE_VEHICLE_RATING


def test_enrichment_agent_unknown_vehicle_sets_vehicle_rating_none(fake_llm):
    sources = _FakeDataSources(vehicle_rating=None)

    enrichment = enrichment_agent(APPLICANT, llm=_llm_returning(fake_llm, []), sources=sources)

    assert enrichment.vehicle_rating is None


def test_enrichment_agent_sources_none_reads_mock_sources_file(fake_llm):
    applicant = APPLICANT.model_copy(update={"license_number": DEFAULT_FILE_LICENSE})

    enrichment = enrichment_agent(applicant, llm=_llm_returning(fake_llm, ["dui"]))

    assert enrichment.driving_record == DEFAULT_FILE_DRIVING_RECORD


# ---------- enrichment_agent: risk flags ----------


@pytest.mark.parametrize(
    "llm_flags",
    [flags for _, flags in PASSED_THROUGH_FLAGS],
    ids=[case_id for case_id, _ in PASSED_THROUGH_FLAGS],
)
def test_enrichment_agent_clean_record_passes_llm_flags_through(fake_llm, llm_flags):
    sources = _FakeDataSources()

    enrichment = enrichment_agent(
        APPLICANT, llm=_llm_returning(fake_llm, llm_flags), sources=sources
    )

    assert enrichment.risk_flags == llm_flags


def test_enrichment_agent_duplicate_llm_flags_are_deduplicated(fake_llm):
    llm = _llm_returning(fake_llm, ["moving_violation", "moving_violation"])

    enrichment = enrichment_agent(APPLICANT, llm=llm, sources=_FakeDataSources())

    assert enrichment.risk_flags == ["moving_violation"]


def test_enrichment_agent_llm_flags_out_of_order_returns_sorted_flags(fake_llm):
    llm = _llm_returning(fake_llm, ["moving_violation", "high_theft_vehicle", "at_fault_accident"])

    enrichment = enrichment_agent(APPLICANT, llm=llm, sources=_FakeDataSources())

    assert enrichment.risk_flags == ["at_fault_accident", "high_theft_vehicle", "moving_violation"]


# ---------- enrichment_agent: guaranteed-flag guardrails ----------


def test_enrichment_agent_dui_on_record_llm_omits_dui_adds_dui_flag(fake_llm):
    sources = _FakeDataSources(driving_record=DUI_DRIVING_RECORD)

    enrichment = enrichment_agent(APPLICANT, llm=_llm_returning(fake_llm, []), sources=sources)

    assert "dui" in enrichment.risk_flags


def test_enrichment_agent_no_dui_on_record_llm_omits_dui_has_no_dui_flag(fake_llm):
    sources = _FakeDataSources(driving_record=CLEAN_DRIVING_RECORD)

    enrichment = enrichment_agent(APPLICANT, llm=_llm_returning(fake_llm, []), sources=sources)

    assert "dui" not in enrichment.risk_flags


def test_enrichment_agent_unknown_vehicle_llm_omits_flag_adds_unknown_vehicle(fake_llm):
    sources = _FakeDataSources(vehicle_rating=None)

    enrichment = enrichment_agent(APPLICANT, llm=_llm_returning(fake_llm, []), sources=sources)

    assert "unknown_vehicle" in enrichment.risk_flags


def test_enrichment_agent_known_vehicle_llm_omits_flag_has_no_unknown_vehicle(fake_llm):
    sources = _FakeDataSources(vehicle_rating=SOURCE_VEHICLE_RATING)

    enrichment = enrichment_agent(APPLICANT, llm=_llm_returning(fake_llm, []), sources=sources)

    assert "unknown_vehicle" not in enrichment.risk_flags


def test_enrichment_agent_dui_and_unknown_vehicle_merges_guaranteed_flags_sorted(fake_llm):
    # Guaranteed flags merge with the LLM's flags, de-duplicated and sorted.
    sources = _FakeDataSources(driving_record=DUI_DRIVING_RECORD, vehicle_rating=None)
    llm = _llm_returning(fake_llm, ["multiple_at_fault_accidents", "dui"])

    enrichment = enrichment_agent(APPLICANT, llm=llm, sources=sources)

    assert enrichment.risk_flags == ["dui", "multiple_at_fault_accidents", "unknown_vehicle"]


def test_enrichment_agent_any_input_leaves_applicant_unchanged(fake_llm):
    applicant = APPLICANT.model_copy(deep=True)

    enrichment_agent(applicant, llm=_llm_returning(fake_llm, []), sources=_FakeDataSources())

    assert applicant == APPLICANT


# ---------- enrichment_agent: LLM wiring ----------


def test_enrichment_agent_one_applicant_makes_one_llm_call(fake_llm):
    llm = _llm_returning(fake_llm, [])

    enrichment_agent(APPLICANT, llm=llm, sources=_FakeDataSources())

    assert len(llm.calls) == 1


def test_enrichment_agent_calls_llm_as_enrichment_agent(fake_llm):
    llm = _llm_returning(fake_llm, [])

    enrichment_agent(APPLICANT, llm=llm, sources=_FakeDataSources())

    assert llm.calls[0].agent_name == "enrichment_agent"


def test_enrichment_agent_requests_risk_flags_response_model(fake_llm):
    llm = _llm_returning(fake_llm, [])

    enrichment_agent(APPLICANT, llm=llm, sources=_FakeDataSources())

    assert llm.calls[0].response_model is RiskFlags


@pytest.mark.parametrize("flag", ALLOWED_FLAGS, ids=ALLOWED_FLAGS)
def test_enrichment_agent_system_prompt_lists_allowed_flag(fake_llm, flag):
    llm = _llm_returning(fake_llm, [])

    enrichment_agent(APPLICANT, llm=llm, sources=_FakeDataSources())

    assert flag in llm.calls[0].system_prompt


@pytest.mark.parametrize(
    "expected_text",
    [text for _, text in RECORD_VALUES_IN_PROMPT],
    ids=[case_id for case_id, _ in RECORD_VALUES_IN_PROMPT],
)
def test_enrichment_agent_user_prompt_contains_record_value(fake_llm, expected_text):
    llm = _llm_returning(fake_llm, [])
    sources = _FakeDataSources(driving_record=SOURCE_DRIVING_RECORD)

    enrichment_agent(APPLICANT, llm=llm, sources=sources)

    assert expected_text in llm.calls[0].user_prompt


# ---------- enrichment_agent: source wiring ----------


def test_enrichment_agent_queries_records_with_applicant_license_number(fake_llm):
    sources = _FakeDataSources()

    enrichment_agent(APPLICANT, llm=_llm_returning(fake_llm, []), sources=sources)

    assert {
        ("get_driving_record", LICENSE_NUMBER),
        ("get_claims_history", LICENSE_NUMBER),
    } <= set(sources.calls)


def test_enrichment_agent_looks_up_vehicle_by_applicant_year_make_model(fake_llm):
    sources = _FakeDataSources()

    enrichment_agent(APPLICANT, llm=_llm_returning(fake_llm, []), sources=sources)

    assert ("get_vehicle_rating", 2019, "Honda", "Civic") in sources.calls


# ---------- enrichment_agent: failures ----------


def test_enrichment_agent_license_number_none_raises_value_error():
    applicant = _applicant_without_license()

    with pytest.raises(ValueError, match="license_number"):
        enrichment_agent(applicant, llm=_ExplodingLLM(), sources=_FakeDataSources())


def test_enrichment_agent_license_number_none_does_not_call_llm():
    applicant = _applicant_without_license()

    with suppress(ValueError):
        # _ExplodingLLM fails the test if the LLM is called
        enrichment_agent(applicant, llm=_ExplodingLLM(), sources=_FakeDataSources())


def test_enrichment_agent_license_number_none_does_not_query_sources():
    applicant = _applicant_without_license()
    sources = _FakeDataSources()

    with suppress(ValueError):
        enrichment_agent(applicant, llm=_ExplodingLLM(), sources=sources)

    assert sources.calls == []


def test_enrichment_agent_llm_returns_unknown_flag_raises_response_error(fake_llm):
    llm = _llm_returning(fake_llm, ["speeding_enthusiast"])

    with pytest.raises(LLMResponseError):
        enrichment_agent(APPLICANT, llm=llm, sources=_FakeDataSources())


def test_enrichment_agent_llm_times_out_propagates_timeout_error():
    with pytest.raises(TimeoutError, match="foundry request timed out"):
        enrichment_agent(APPLICANT, llm=_TimingOutLLM(), sources=_FakeDataSources())


def test_enrichment_agent_unknown_license_propagates_not_found():
    sources = _FakeDataSources(known_licenses=())

    with pytest.raises(SourceRecordNotFoundError, match=LICENSE_NUMBER):
        enrichment_agent(APPLICANT, llm=_ExplodingLLM(), sources=sources)


def test_enrichment_agent_unknown_license_does_not_call_llm():
    sources = _FakeDataSources(known_licenses=())

    with suppress(SourceRecordNotFoundError):
        # _ExplodingLLM fails the test if the LLM is called
        enrichment_agent(APPLICANT, llm=_ExplodingLLM(), sources=sources)
