"""Unit tests for the orchestrator, intake -> enrichment only (FakeLLMClient, no real API)."""

import copy
import json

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
from underwriting_pipeline.llm_client import LLMClient, LLMConfigError, LLMResponseError, Usage
from underwriting_pipeline.model_fallback import FALLBACK_MODEL_ENV_VAR, FallbackLLM
from underwriting_pipeline.orchestrator import build_default_llm, run_case

FALLBACK_MODEL = "claude-sonnet-4-6"
TRACED_USAGE = Usage(tokens_in=100, tokens_out=20)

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


@pytest.fixture(autouse=True)
def _run_in_temporary_directory(tmp_path, monkeypatch):
    """Tests that pass no trace_writer use the default traces/ folder: keep it out of the repo."""
    monkeypatch.chdir(tmp_path)


class _FakeClock:
    """Monotonic clock in seconds that moves 0.25 s per call, so each step lasts 250 ms."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        self.now += 0.25
        return self.now


def _trace_writer(directory):
    # Imported here so the tests above keep running while tracing.py does not exist yet.
    from underwriting_pipeline.tracing import TraceWriter

    return TraceWriter(directory)


def _run_traced_case(tmp_path, llm, sources) -> CaseRecord:
    return run_case(
        RAW_APPLICATION,
        llm=llm,
        sources=sources,
        store=CaseStore(tmp_path),
        trace_writer=_trace_writer(tmp_path / "traces"),
        clock=_FakeClock(),
    )


def _trace_lines(tmp_path) -> list[dict]:
    text = (tmp_path / "traces" / "APP-001.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def _happy_trace_lines(fake_llm, tmp_path) -> list[dict]:
    llm = fake_llm(
        {"intake_agent": _normalized_applicant(), "enrichment_agent": RiskFlags(risk_flags=[])},
        usage=TRACED_USAGE,
    )
    _run_traced_case(tmp_path, llm, _FakeDataSources())
    return _trace_lines(tmp_path)


def _missing_fields_trace_lines(fake_llm, tmp_path) -> list[dict]:
    _run_traced_case(tmp_path, _missing_fields_llm(fake_llm), _ExplodingDataSources())
    return _trace_lines(tmp_path)


def _failing_enrichment_llm(fake_llm):
    return fake_llm({"intake_agent": _normalized_applicant(), "enrichment_agent": "not json"})


def _run_failing_traced_case(fake_llm, tmp_path) -> str:
    """Run a case whose enrichment LLM reply is invalid; return the raised error's message."""
    try:
        _run_traced_case(tmp_path, _failing_enrichment_llm(fake_llm), _FakeDataSources())
    except LLMResponseError as error:
        return str(error)
    raise AssertionError("run_case did not raise LLMResponseError")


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


# ---------- run_case: tracing (one line per step) ----------


def test_run_case_traced_success_writes_intake_then_enrichment_lines(fake_llm, tmp_path):
    lines = _happy_trace_lines(fake_llm, tmp_path)

    assert [line["step"] for line in lines] == ["intake", "enrichment"]


def test_run_case_traced_success_lines_have_status_ok(fake_llm, tmp_path):
    lines = _happy_trace_lines(fake_llm, tmp_path)

    assert [line["status"] for line in lines] == ["ok", "ok"]


def test_run_case_traced_success_lines_name_the_agent(fake_llm, tmp_path):
    lines = _happy_trace_lines(fake_llm, tmp_path)

    assert [line["agent"] for line in lines] == ["intake_agent", "enrichment_agent"]


def test_run_case_traced_success_lines_record_the_model(fake_llm, tmp_path):
    lines = _happy_trace_lines(fake_llm, tmp_path)

    assert [line["model"] for line in lines] == ["fake-model", "fake-model"]


def test_run_case_traced_success_lines_record_the_tokens(fake_llm, tmp_path):
    lines = _happy_trace_lines(fake_llm, tmp_path)

    tokens = [(line["tokens_in"], line["tokens_out"], line["tokens_used"]) for line in lines]
    assert tokens == [(100, 20, 120), (100, 20, 120)]


def test_run_case_traced_success_duration_comes_from_clock(fake_llm, tmp_path):
    lines = _happy_trace_lines(fake_llm, tmp_path)

    assert [line["duration_ms"] for line in lines] == pytest.approx([250.0, 250.0])


def test_run_case_traced_intake_line_output_is_applicant_section(fake_llm, tmp_path):
    lines = _happy_trace_lines(fake_llm, tmp_path)

    assert lines[0]["output"] == _normalized_applicant().model_dump(mode="json")


def test_run_case_traced_intake_line_input_is_raw_application(fake_llm, tmp_path):
    lines = _happy_trace_lines(fake_llm, tmp_path)

    assert (lines[0]["input_source"], lines[0]["input"]) == ("raw_application", RAW_APPLICATION)


def test_run_case_traced_enrichment_line_input_is_applicant_section(fake_llm, tmp_path):
    lines = _happy_trace_lines(fake_llm, tmp_path)

    expected = ("case_record.applicant", _normalized_applicant().model_dump(mode="json"))
    assert (lines[1]["input_source"], lines[1]["input"]) == expected


def test_run_case_traced_every_line_has_record_trace_id(fake_llm, tmp_path):
    llm = _happy_llm(fake_llm)

    record = _run_traced_case(tmp_path, llm, _FakeDataSources())

    assert {line["trace_id"] for line in _trace_lines(tmp_path)} == {record.trace_id}


def test_run_case_traced_missing_fields_intake_ok_enrichment_skipped(fake_llm, tmp_path):
    lines = _missing_fields_trace_lines(fake_llm, tmp_path)

    statuses = [(line["step"], line["status"]) for line in lines]
    assert statuses == [("intake", "ok"), ("enrichment", "skipped")]


def test_run_case_traced_missing_fields_skipped_line_gives_reason(fake_llm, tmp_path):
    lines = _missing_fields_trace_lines(fake_llm, tmp_path)

    assert lines[1]["error"] == "missing fields: date_of_birth, vehicle_year"


def test_run_case_traced_agent_error_writes_error_line(fake_llm, tmp_path):
    _run_failing_traced_case(fake_llm, tmp_path)

    statuses = [(line["step"], line["status"]) for line in _trace_lines(tmp_path)]
    assert statuses == [("intake", "ok"), ("enrichment", "error")]


def test_run_case_traced_agent_error_line_has_error_message(fake_llm, tmp_path):
    message = _run_failing_traced_case(fake_llm, tmp_path)

    assert _trace_lines(tmp_path)[1]["error"] == message


def test_run_case_traced_agent_error_propagates(fake_llm, tmp_path):
    llm = _failing_enrichment_llm(fake_llm)

    with pytest.raises(LLMResponseError):
        _run_traced_case(tmp_path, llm, _FakeDataSources())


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
