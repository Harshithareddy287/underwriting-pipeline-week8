"""Unit tests for the orchestrator, intake -> enrichment only (FakeLLMClient, no real API)."""

import copy

import pytest

from underwriting_pipeline.agents.enrichment_agent import RiskFlags
from underwriting_pipeline.case_record import (
    Applicant,
    CaseRecord,
    CaseStatus,
    CaseStore,
    ClaimsHistory,
    DrivingRecord,
    Enrichment,
    VehicleRating,
)
from underwriting_pipeline.llm_client import LLMClient, LLMConfigError, LLMResponseError
from underwriting_pipeline.model_fallback import FALLBACK_MODEL_ENV_VAR, FallbackLLM
from underwriting_pipeline.orchestrator import build_default_llm, run_case

FALLBACK_MODEL = "claude-sonnet-4-6"

RAW_APPLICATION = {
    "application_id": "APP-001",
    "name": "jane DOE",
    "dob": "03/15/1985",
    "license_number": "TX-D1000001",
    "license_state": "tx",
    "years_licensed": "20 years",
    "vehicle": "2019 honda civic",
    "annual_mileage": "12k miles",
    "coverage_requested": "full coverage",
}

DRIVING_RECORD = DrivingRecord(violations=0, at_fault_accidents=0, dui_count=0)
CLAIMS_HISTORY = ClaimsHistory(claims_count=0, total_paid=0)
VEHICLE_RATING = VehicleRating(safety_rating=5, theft_risk="low")

EXPECTED_ENRICHMENT = Enrichment(
    driving_record=DRIVING_RECORD,
    claims_history=CLAIMS_HISTORY,
    vehicle_rating=VEHICLE_RATING,
    risk_flags=[],
)


def _normalized_applicant(**overrides) -> Applicant:
    fields = {
        "full_name": "Jane Doe",
        "date_of_birth": "1985-03-15",
        "license_number": "TX-D1000001",
        "license_state": "TX",
        "years_licensed": 20,
        "vehicle_year": 2019,
        "vehicle_make": "Honda",
        "vehicle_model": "Civic",
        "annual_mileage": 12000,
        "coverage_requested": "full",
    }
    return Applicant(**{**fields, **overrides})


class _FakeDataSources:
    """In-memory DataSources and spy: fixed clean records; records each vehicle lookup."""

    def __init__(self) -> None:
        self.vehicle_lookups: list[tuple] = []

    def get_driving_record(self, license_number):
        return DRIVING_RECORD

    def get_claims_history(self, license_number):
        return CLAIMS_HISTORY

    def get_vehicle_rating(self, year, make, model):
        self.vehicle_lookups.append((year, make, model))
        return VEHICLE_RATING


class _ExplodingDataSources:
    """DataSources that fails the test if enrichment looks anything up."""

    def get_driving_record(self, license_number):
        raise AssertionError("enrichment must not run for a case with missing fields")

    def get_claims_history(self, license_number):
        raise AssertionError("enrichment must not run for a case with missing fields")

    def get_vehicle_rating(self, year, make, model):
        raise AssertionError("enrichment must not run for a case with missing fields")


def _happy_llm(fake_llm):
    return fake_llm(
        {
            "intake_agent": _normalized_applicant(),
            "enrichment_agent": RiskFlags(risk_flags=[]),
        }
    )


def _missing_fields_llm(fake_llm):
    return fake_llm({"intake_agent": _normalized_applicant(date_of_birth=None, vehicle_year=None)})


def _run_happy_case(fake_llm, tmp_path) -> CaseRecord:
    return run_case(
        RAW_APPLICATION,
        llm=_happy_llm(fake_llm),
        sources=_FakeDataSources(),
        store=CaseStore(tmp_path),
    )


def _run_missing_fields_case(fake_llm, tmp_path) -> CaseRecord:
    return run_case(
        RAW_APPLICATION,
        llm=_missing_fields_llm(fake_llm),
        sources=_ExplodingDataSources(),
        store=CaseStore(tmp_path),
    )


def _record_section_writes(monkeypatch) -> list[tuple[str, str]]:
    """Spy on CaseRecord.write_section (run_case builds its own record, so it cannot be
    injected); the real method still runs, so ownership is still enforced."""
    writes: list[tuple[str, str]] = []
    original_write_section = CaseRecord.write_section

    def _spy(self, agent_name, section_name, value):
        writes.append((agent_name, section_name))
        original_write_section(self, agent_name, section_name, value)

    monkeypatch.setattr(CaseRecord, "write_section", _spy)
    return writes


# ---------- run_case: happy path (intake -> enrichment) ----------


def test_run_case_application_id_becomes_case_id(fake_llm, tmp_path):
    record = _run_happy_case(fake_llm, tmp_path)

    assert record.case_id == "APP-001"


def test_run_case_all_steps_succeed_status_completed(fake_llm, tmp_path):
    record = _run_happy_case(fake_llm, tmp_path)

    assert record.status == CaseStatus.COMPLETED


def test_run_case_all_steps_succeed_no_escalation_reason(fake_llm, tmp_path):
    record = _run_happy_case(fake_llm, tmp_path)

    assert record.escalation_reason is None


def test_run_case_raw_application_kept_on_record(fake_llm, tmp_path):
    record = _run_happy_case(fake_llm, tmp_path)

    assert record.raw_application == RAW_APPLICATION


def test_run_case_raw_application_not_mutated(fake_llm, tmp_path):
    raw_application = copy.deepcopy(RAW_APPLICATION)

    run_case(
        raw_application,
        llm=_happy_llm(fake_llm),
        sources=_FakeDataSources(),
        store=CaseStore(tmp_path),
    )

    assert raw_application == RAW_APPLICATION


def test_run_case_intake_result_written_to_applicant_section(fake_llm, tmp_path):
    record = _run_happy_case(fake_llm, tmp_path)

    assert record.applicant == _normalized_applicant()


def test_run_case_enrichment_result_written_to_enrichment_section(fake_llm, tmp_path):
    record = _run_happy_case(fake_llm, tmp_path)

    assert record.enrichment == EXPECTED_ENRICHMENT


def test_run_case_sections_written_via_write_section_by_owner(fake_llm, tmp_path, monkeypatch):
    writes = _record_section_writes(monkeypatch)

    _run_happy_case(fake_llm, tmp_path)

    assert writes == [("intake_agent", "applicant"), ("enrichment_agent", "enrichment")]


def test_run_case_agents_run_in_order_intake_then_enrichment(fake_llm, tmp_path):
    llm = _happy_llm(fake_llm)

    run_case(RAW_APPLICATION, llm=llm, sources=_FakeDataSources(), store=CaseStore(tmp_path))

    assert [call.agent_name for call in llm.calls] == ["intake_agent", "enrichment_agent"]


def test_run_case_enrichment_receives_applicant_from_intake(fake_llm, tmp_path):
    sources = _FakeDataSources()

    run_case(RAW_APPLICATION, llm=_happy_llm(fake_llm), sources=sources, store=CaseStore(tmp_path))

    assert sources.vehicle_lookups == [(2019, "Honda", "Civic")]


# ---------- run_case: missing-fields routing ----------


def test_run_case_missing_fields_status_needs_human_review(fake_llm, tmp_path):
    record = _run_missing_fields_case(fake_llm, tmp_path)

    assert record.status == CaseStatus.NEEDS_HUMAN_REVIEW


def test_run_case_missing_fields_escalation_reason_lists_fields(fake_llm, tmp_path):
    record = _run_missing_fields_case(fake_llm, tmp_path)

    assert record.escalation_reason == "missing fields: date_of_birth, vehicle_year"


def test_run_case_missing_fields_skips_enrichment(fake_llm, tmp_path):
    llm = _missing_fields_llm(fake_llm)

    run_case(RAW_APPLICATION, llm=llm, sources=_ExplodingDataSources(), store=CaseStore(tmp_path))

    assert [call.agent_name for call in llm.calls] == ["intake_agent"]


def test_run_case_missing_fields_enrichment_section_none(fake_llm, tmp_path):
    record = _run_missing_fields_case(fake_llm, tmp_path)

    assert record.enrichment is None


# ---------- run_case: case store ----------


def test_run_case_completed_case_saved_and_loads_back_equal(fake_llm, tmp_path):
    record = _run_happy_case(fake_llm, tmp_path)

    loaded = CaseStore(tmp_path).load("APP-001")

    assert loaded == record


def test_run_case_escalated_case_saved_and_loads_back_equal(fake_llm, tmp_path):
    record = _run_missing_fields_case(fake_llm, tmp_path)

    loaded = CaseStore(tmp_path).load("APP-001")

    assert loaded == record


# ---------- run_case: errors (retry / escalate come in branch 10) ----------


def test_run_case_enrichment_llm_error_propagates(fake_llm, tmp_path):
    llm = fake_llm(
        {
            "intake_agent": _normalized_applicant(),
            "enrichment_agent": "not json",
        }
    )

    with pytest.raises(LLMResponseError):
        run_case(RAW_APPLICATION, llm=llm, sources=_FakeDataSources(), store=CaseStore(tmp_path))


# ---------- build_default_llm ----------


def test_build_default_llm_returns_fallback_llm(monkeypatch):
    monkeypatch.setenv(FALLBACK_MODEL_ENV_VAR, FALLBACK_MODEL)

    llm = build_default_llm()

    assert isinstance(llm, FallbackLLM)


def test_build_default_llm_primary_uses_per_agent_models(monkeypatch):
    monkeypatch.setenv(FALLBACK_MODEL_ENV_VAR, FALLBACK_MODEL)

    llm = build_default_llm()

    assert (type(llm.primary), llm.primary.model) == (LLMClient, None)


def test_build_default_llm_fallback_uses_fallback_model(monkeypatch):
    monkeypatch.setenv(FALLBACK_MODEL_ENV_VAR, FALLBACK_MODEL)

    llm = build_default_llm()

    assert llm.fallback.model == FALLBACK_MODEL


def test_build_default_llm_fallback_model_env_missing_raises_config_error(monkeypatch):
    monkeypatch.delenv(FALLBACK_MODEL_ENV_VAR, raising=False)

    with pytest.raises(LLMConfigError):
        build_default_llm()
