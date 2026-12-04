"""Unit tests for the orchestrator, the full four-agent pipeline (fakes, no real API)."""

import copy
import json
from contextlib import suppress

import pytest

from underwriting_pipeline.agents.enrichment_agent import RiskFlags
from underwriting_pipeline.agents.recommendation_agent import RecommendationResult
from underwriting_pipeline.agents.risk_scoring_agent import RiskScoreResult
from underwriting_pipeline.case_record import (
    Applicant,
    CaseRecord,
    CaseStatus,
    CaseStore,
    ClaimsHistory,
    Decision,
    DrivingRecord,
    Enrichment,
    RiskAssessment,
    VehicleRating,
)
from underwriting_pipeline.credit_bureau import CreditBureauTimeoutError, CreditReport
from underwriting_pipeline.llm_client import LLMClient, LLMConfigError, LLMResponseError, Usage
from underwriting_pipeline.model_fallback import FALLBACK_MODEL_ENV_VAR, FallbackLLM
from underwriting_pipeline.openai_client import OpenAIClient
from underwriting_pipeline.orchestrator import build_default_llm, run_case
from underwriting_pipeline.tracing import TraceWriter

FALLBACK_MODEL = "gpt-6-sol"
TRACED_USAGE = Usage(tokens_in=100, tokens_out=20)
# FakeLLMClient reports "fake-model": 100 x $1 / 1M + 20 x $2 / 1M = $0.00014 per LLM step.
TEST_PRICING = {"models": {"fake-model": {"input": 1.0, "output": 2.0}}}
LLM_STEP_COST = 0.00014
NO_PRICES = {"models": {}}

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

LICENSE_NUMBER = "TX-D1000001"
# Not the data file's tier for this license ("excellent"), so it proves the fake bureau was used.
BUREAU_TIER = "good"
RISK_SCORE_RESULT = RiskScoreResult(
    risk_score=0.2, risk_factors=["clean driving record"], confidence=0.9
)
EXPECTED_RISK = RiskAssessment(
    credit_tier=BUREAU_TIER, risk_score=0.2, risk_factors=["clean driving record"], confidence=0.9
)
MISSING_FIELDS_REASON = "missing fields: date_of_birth, vehicle_year"
RECOMMENDATION_RESULT = RecommendationResult(
    decision="APPROVE", rationale="Clean, low-risk driver."
)
EXPECTED_DECISION = Decision(decision="APPROVE", rationale="Clean, low-risk driver.")
# Above the 0.70 DENY band edge, so the LLM's APPROVE conflicts with the band.
HIGH_RISK_SCORE_RESULT = RiskScoreResult(
    risk_score=0.85, risk_factors=["DUI on record"], confidence=0.9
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


class _FakeCreditBureau:
    """Credit bureau fake and spy: returns BUREAU_TIER and records each license number."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def get_credit_report(self, license_number):
        self.calls.append(license_number)
        return CreditReport(credit_tier=BUREAU_TIER)


class _ExplodingCreditBureau:
    """Credit bureau that fails the test if it is called."""

    def get_credit_report(self, license_number):
        raise AssertionError("the credit bureau must not be called for a case with missing fields")


class _TimingOutCreditBureau:
    """Credit bureau that always times out."""

    def get_credit_report(self, license_number):
        raise CreditBureauTimeoutError(f"Credit bureau timed out for '{license_number}'")


HAPPY_RESPONSES = {
    "intake_agent": _normalized_applicant(),
    "enrichment_agent": RiskFlags(risk_flags=[]),
    "risk_scoring_agent": RISK_SCORE_RESULT,
    "recommendation_agent": RECOMMENDATION_RESULT,
}


def _happy_llm(fake_llm):
    return fake_llm(HAPPY_RESPONSES)


def _missing_fields_llm(fake_llm):
    return fake_llm({"intake_agent": _normalized_applicant(date_of_birth=None, vehicle_year=None)})


def _run_happy_case(fake_llm, tmp_path) -> CaseRecord:
    return run_case(
        RAW_APPLICATION,
        llm=_happy_llm(fake_llm),
        sources=_FakeDataSources(),
        store=CaseStore(tmp_path),
        credit_bureau=_FakeCreditBureau(),
        pricing=TEST_PRICING,
    )


def _run_missing_fields_case(fake_llm, tmp_path) -> CaseRecord:
    return run_case(
        RAW_APPLICATION,
        llm=_missing_fields_llm(fake_llm),
        sources=_ExplodingDataSources(),
        store=CaseStore(tmp_path),
        credit_bureau=_ExplodingCreditBureau(),
        pricing=TEST_PRICING,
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
    return TraceWriter(directory)


def _run_traced_case(tmp_path, llm, sources) -> CaseRecord:
    return run_case(
        RAW_APPLICATION,
        llm=llm,
        sources=sources,
        store=CaseStore(tmp_path),
        trace_writer=_trace_writer(tmp_path / "traces"),
        clock=_FakeClock(),
        credit_bureau=_FakeCreditBureau(),
        pricing=TEST_PRICING,
    )


def _trace_lines(tmp_path) -> list[dict]:
    text = (tmp_path / "traces" / "APP-001.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def _happy_trace_lines(fake_llm, tmp_path) -> list[dict]:
    llm = fake_llm(HAPPY_RESPONSES, usage=TRACED_USAGE)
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


def _run_with_credit_bureau(
    tmp_path, llm, credit_bureau, sources=None, pricing=TEST_PRICING
) -> CaseRecord:
    return run_case(
        RAW_APPLICATION,
        llm=llm,
        sources=sources if sources is not None else _FakeDataSources(),
        store=CaseStore(tmp_path),
        trace_writer=_trace_writer(tmp_path / "traces"),
        clock=_FakeClock(),
        credit_bureau=credit_bureau,
        pricing=pricing,
    )


def _run_credit_timeout_case(llm, tmp_path) -> str:
    """Run a case whose credit bureau times out; return the raised error's message."""
    try:
        _run_with_credit_bureau(tmp_path, llm, _TimingOutCreditBureau())
    except CreditBureauTimeoutError as error:
        return str(error)
    raise AssertionError("run_case did not raise CreditBureauTimeoutError")


# ---------- run_case: happy path (all four agents) ----------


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
        credit_bureau=_FakeCreditBureau(),
        pricing=TEST_PRICING,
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

    assert writes == [
        ("intake_agent", "applicant"),
        ("enrichment_agent", "enrichment"),
        ("risk_scoring_agent", "risk"),
        ("recommendation_agent", "decision"),
    ]


def test_run_case_agents_run_in_pipeline_order(fake_llm, tmp_path):
    llm = _happy_llm(fake_llm)

    run_case(
        RAW_APPLICATION,
        llm=llm,
        sources=_FakeDataSources(),
        store=CaseStore(tmp_path),
        credit_bureau=_FakeCreditBureau(),
        pricing=TEST_PRICING,
    )

    agent_names = [call.agent_name for call in llm.calls]
    assert agent_names == [
        "intake_agent",
        "enrichment_agent",
        "risk_scoring_agent",
        "recommendation_agent",
    ]


def test_run_case_enrichment_receives_applicant_from_intake(fake_llm, tmp_path):
    sources = _FakeDataSources()

    run_case(
        RAW_APPLICATION,
        llm=_happy_llm(fake_llm),
        sources=sources,
        store=CaseStore(tmp_path),
        credit_bureau=_FakeCreditBureau(),
        pricing=TEST_PRICING,
    )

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

    run_case(
        RAW_APPLICATION,
        llm=llm,
        sources=_ExplodingDataSources(),
        store=CaseStore(tmp_path),
        credit_bureau=_ExplodingCreditBureau(),
        pricing=TEST_PRICING,
    )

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
        run_case(
            RAW_APPLICATION,
            llm=llm,
            sources=_FakeDataSources(),
            store=CaseStore(tmp_path),
            credit_bureau=_FakeCreditBureau(),
            pricing=TEST_PRICING,
        )


# ---------- run_case: tracing (one line per step) ----------


def test_run_case_traced_success_writes_lines_in_step_order(fake_llm, tmp_path):
    lines = _happy_trace_lines(fake_llm, tmp_path)

    steps = [line["step"] for line in lines]
    assert steps == ["intake", "enrichment", "credit_check", "risk_scoring", "recommendation"]


def test_run_case_traced_success_lines_have_status_ok(fake_llm, tmp_path):
    lines = _happy_trace_lines(fake_llm, tmp_path)

    assert [line["status"] for line in lines] == ["ok", "ok", "ok", "ok", "ok"]


def test_run_case_traced_success_lines_name_the_agent(fake_llm, tmp_path):
    lines = _happy_trace_lines(fake_llm, tmp_path)

    agents = [line["agent"] for line in lines]
    assert agents == [
        "intake_agent",
        "enrichment_agent",
        "credit_bureau",
        "risk_scoring_agent",
        "recommendation_agent",
    ]


def test_run_case_traced_success_lines_record_the_model(fake_llm, tmp_path):
    lines = _happy_trace_lines(fake_llm, tmp_path)

    models = [line["model"] for line in lines]
    assert models == ["fake-model", "fake-model", None, "fake-model", "fake-model"]


def test_run_case_traced_success_lines_record_the_tokens(fake_llm, tmp_path):
    lines = _happy_trace_lines(fake_llm, tmp_path)

    tokens = [(line["tokens_in"], line["tokens_out"], line["tokens_used"]) for line in lines]
    assert tokens == [(100, 20, 120), (100, 20, 120), (0, 0, 0), (100, 20, 120), (100, 20, 120)]


def test_run_case_traced_success_duration_comes_from_clock(fake_llm, tmp_path):
    lines = _happy_trace_lines(fake_llm, tmp_path)

    durations = [line["duration_ms"] for line in lines]
    assert durations == pytest.approx([250.0, 250.0, 250.0, 500.0, 250.0])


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


def test_run_case_traced_missing_fields_middle_steps_skipped_recommendation_ok(fake_llm, tmp_path):
    lines = _missing_fields_trace_lines(fake_llm, tmp_path)

    statuses = [(line["step"], line["status"]) for line in lines]
    assert statuses == [
        ("intake", "ok"),
        ("enrichment", "skipped"),
        ("credit_check", "skipped"),
        ("risk_scoring", "skipped"),
        ("recommendation", "ok"),
    ]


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


# ---------- run_case: risk scoring and credit check ----------


def test_run_case_risk_result_written_to_risk_section(fake_llm, tmp_path):
    record = _run_with_credit_bureau(tmp_path, _happy_llm(fake_llm), _FakeCreditBureau())

    assert record.risk == EXPECTED_RISK


def test_run_case_risk_credit_tier_comes_from_credit_bureau(fake_llm, tmp_path):
    record = _run_with_credit_bureau(tmp_path, _happy_llm(fake_llm), _FakeCreditBureau())

    assert record.risk.credit_tier == BUREAU_TIER


def test_run_case_credit_bureau_called_with_applicant_license_number(fake_llm, tmp_path):
    credit_bureau = _FakeCreditBureau()

    _run_with_credit_bureau(tmp_path, _happy_llm(fake_llm), credit_bureau)

    assert credit_bureau.calls == [LICENSE_NUMBER]


def test_run_case_traced_credit_check_line_fields(fake_llm, tmp_path):
    _run_with_credit_bureau(tmp_path, _happy_llm(fake_llm), _FakeCreditBureau())

    line = _trace_lines(tmp_path)[2]
    checked_fields = ["agent", "model", "input_source", "input", "output", "status", "tokens_used"]
    assert {name: line[name] for name in checked_fields} == {
        "agent": "credit_bureau",
        "model": None,
        "input_source": "credit_bureau_api",
        "input": LICENSE_NUMBER,
        "output": BUREAU_TIER,
        "status": "ok",
        "tokens_used": 0,
    }


def test_run_case_traced_credit_check_line_duration_comes_from_clock(fake_llm, tmp_path):
    _run_with_credit_bureau(tmp_path, _happy_llm(fake_llm), _FakeCreditBureau())

    assert _trace_lines(tmp_path)[2]["duration_ms"] == pytest.approx(250.0)


def test_run_case_traced_risk_scoring_line_input_is_case_record_sections(fake_llm, tmp_path):
    _run_with_credit_bureau(tmp_path, _happy_llm(fake_llm), _FakeCreditBureau())

    line = _trace_lines(tmp_path)[3]
    expected_input = {
        "applicant": _normalized_applicant().model_dump(mode="json"),
        "enrichment": EXPECTED_ENRICHMENT.model_dump(mode="json"),
    }
    assert (line["input_source"], line["input"]) == ("case_record", expected_input)


def test_run_case_traced_risk_scoring_duration_excludes_credit_check(fake_llm, tmp_path):
    _run_with_credit_bureau(tmp_path, _happy_llm(fake_llm), _FakeCreditBureau())

    # Clock reads: risk start 0.25, bureau 0.5 -> 0.75, risk end 1.0: 750 ms minus 250 ms.
    assert _trace_lines(tmp_path)[3]["duration_ms"] == pytest.approx(500.0)


# ---------- run_case: risk scoring skipped for missing fields ----------


def test_run_case_missing_fields_does_not_call_credit_bureau(fake_llm, tmp_path):
    _run_with_credit_bureau(
        tmp_path,
        _missing_fields_llm(fake_llm),
        _ExplodingCreditBureau(),
        sources=_ExplodingDataSources(),
    )


def test_run_case_missing_fields_risk_section_none(fake_llm, tmp_path):
    record = _run_missing_fields_case(fake_llm, tmp_path)

    assert record.risk is None


def test_run_case_traced_missing_fields_every_skipped_line_gives_reason(fake_llm, tmp_path):
    lines = _missing_fields_trace_lines(fake_llm, tmp_path)

    skipped_errors = [line["error"] for line in lines[1:4]]
    assert skipped_errors == [MISSING_FIELDS_REASON] * 3


# ---------- run_case: credit bureau timeout (retry / escalate come in branch 10) ----------


def test_run_case_credit_bureau_timeout_propagates(fake_llm, tmp_path):
    llm = _happy_llm(fake_llm)

    with pytest.raises(CreditBureauTimeoutError):
        _run_with_credit_bureau(tmp_path, llm, _TimingOutCreditBureau())


def test_run_case_credit_bureau_timeout_does_not_call_risk_llm(fake_llm, tmp_path):
    llm = _happy_llm(fake_llm)

    _run_credit_timeout_case(llm, tmp_path)

    assert [call.agent_name for call in llm.calls] == ["intake_agent", "enrichment_agent"]


def test_run_case_traced_credit_bureau_timeout_writes_error_lines(fake_llm, tmp_path):
    _run_credit_timeout_case(_happy_llm(fake_llm), tmp_path)

    statuses = [(line["step"], line["status"]) for line in _trace_lines(tmp_path)]
    assert statuses == [
        ("intake", "ok"),
        ("enrichment", "ok"),
        ("credit_check", "error"),
        ("risk_scoring", "error"),
    ]


def test_run_case_traced_credit_bureau_timeout_line_has_error_message(fake_llm, tmp_path):
    message = _run_credit_timeout_case(_happy_llm(fake_llm), tmp_path)

    assert _trace_lines(tmp_path)[2]["error"] == message


# ---------- run_case: recommendation ----------


def test_run_case_decision_written_to_decision_section(fake_llm, tmp_path):
    record = _run_with_credit_bureau(tmp_path, _happy_llm(fake_llm), _FakeCreditBureau())

    assert record.decision == EXPECTED_DECISION


def test_run_case_traced_recommendation_line_records_agent_model_and_tokens(fake_llm, tmp_path):
    _run_with_credit_bureau(
        tmp_path, fake_llm(HAPPY_RESPONSES, usage=TRACED_USAGE), _FakeCreditBureau()
    )

    line = _trace_lines(tmp_path)[4]
    assert (line["agent"], line["model"], line["tokens_used"]) == (
        "recommendation_agent",
        "fake-model",
        120,
    )


def test_run_case_traced_recommendation_line_input_is_case_record_and_status(fake_llm, tmp_path):
    _run_with_credit_bureau(tmp_path, _happy_llm(fake_llm), _FakeCreditBureau())

    line = _trace_lines(tmp_path)[4]
    expected_input = {
        "applicant": _normalized_applicant().model_dump(mode="json"),
        "enrichment": EXPECTED_ENRICHMENT.model_dump(mode="json"),
        "risk": EXPECTED_RISK.model_dump(mode="json"),
        "status": "IN_PROGRESS",
    }
    assert (line["input_source"], line["input"]) == ("case_record", expected_input)


def test_run_case_traced_recommendation_line_output_is_decision(fake_llm, tmp_path):
    _run_with_credit_bureau(tmp_path, _happy_llm(fake_llm), _FakeCreditBureau())

    assert _trace_lines(tmp_path)[4]["output"] == EXPECTED_DECISION.model_dump(mode="json")


# ---------- run_case: recommendation band guardrail ----------


def _band_conflict_llm(fake_llm):
    """Risk score 0.85 (DENY band) while the recommendation LLM says APPROVE."""
    return fake_llm({**HAPPY_RESPONSES, "risk_scoring_agent": HIGH_RISK_SCORE_RESULT})


def test_run_case_llm_decision_conflicts_with_band_returns_refer(fake_llm, tmp_path):
    record = _run_with_credit_bureau(tmp_path, _band_conflict_llm(fake_llm), _FakeCreditBureau())

    assert record.decision.decision == "REFER"


def test_run_case_band_conflict_refer_ends_completed(fake_llm, tmp_path):
    record = _run_with_credit_bureau(tmp_path, _band_conflict_llm(fake_llm), _FakeCreditBureau())

    assert record.status == CaseStatus.COMPLETED


# ---------- run_case: recommendation for missing fields ----------


def test_run_case_missing_fields_decision_refer(fake_llm, tmp_path):
    record = _run_missing_fields_case(fake_llm, tmp_path)

    assert record.decision.decision == "REFER"


def test_run_case_missing_fields_status_stays_needs_human_review_after_decision(
    fake_llm, tmp_path, monkeypatch
):
    writes = _record_section_writes(monkeypatch)

    record = _run_missing_fields_case(fake_llm, tmp_path)

    assert (writes[-1], record.status) == (
        ("recommendation_agent", "decision"),
        CaseStatus.NEEDS_HUMAN_REVIEW,
    )


def test_run_case_traced_missing_fields_recommendation_line_has_no_llm_use(fake_llm, tmp_path):
    lines = _missing_fields_trace_lines(fake_llm, tmp_path)

    line = lines[4]
    assert (line["step"], line["status"], line["model"], line["tokens_used"]) == (
        "recommendation",
        "ok",
        None,
        0,
    )


# ---------- run_case: recommendation LLM error (retry / escalate come in branch 10) ----------


def _failing_recommendation_llm(fake_llm):
    return fake_llm({**HAPPY_RESPONSES, "recommendation_agent": "not json"})


def test_run_case_recommendation_llm_error_propagates(fake_llm, tmp_path):
    llm = _failing_recommendation_llm(fake_llm)

    with pytest.raises(LLMResponseError):
        _run_with_credit_bureau(tmp_path, llm, _FakeCreditBureau())


def test_run_case_traced_recommendation_llm_error_writes_error_line(fake_llm, tmp_path):
    with suppress(LLMResponseError):
        _run_with_credit_bureau(
            tmp_path, _failing_recommendation_llm(fake_llm), _FakeCreditBureau()
        )

    statuses = [(line["step"], line["status"]) for line in _trace_lines(tmp_path)]
    assert statuses[-1] == ("recommendation", "error")


# ---------- run_case: cost per trace line ----------


def test_run_case_traced_lines_carry_cost_usd(fake_llm, tmp_path):
    lines = _happy_trace_lines(fake_llm, tmp_path)

    costs = [line["cost_usd"] for line in lines]
    assert costs == pytest.approx([LLM_STEP_COST, LLM_STEP_COST, 0.0, LLM_STEP_COST, LLM_STEP_COST])


def test_run_case_traced_unknown_model_cost_usd_none(fake_llm, tmp_path):
    llm = fake_llm(HAPPY_RESPONSES, usage=TRACED_USAGE)

    _run_with_credit_bureau(tmp_path, llm, _FakeCreditBureau(), pricing=NO_PRICES)

    assert [line["cost_usd"] for line in _trace_lines(tmp_path)] == [None, None, 0.0, None, None]


def test_run_case_unknown_model_price_case_still_completes(fake_llm, tmp_path):
    llm = fake_llm(HAPPY_RESPONSES, usage=TRACED_USAGE)

    record = _run_with_credit_bureau(tmp_path, llm, _FakeCreditBureau(), pricing=NO_PRICES)

    assert record.status == CaseStatus.COMPLETED


def test_run_case_unknown_model_price_logs_warning(fake_llm, tmp_path, capsys):
    llm = fake_llm(HAPPY_RESPONSES, usage=TRACED_USAGE)

    _run_with_credit_bureau(tmp_path, llm, _FakeCreditBureau(), pricing=NO_PRICES)

    captured = capsys.readouterr()
    assert "pricing_unknown_model" in captured.out + captured.err


# ---------- build_default_llm ----------


def test_build_default_llm_returns_fallback_llm(monkeypatch):
    monkeypatch.setenv(FALLBACK_MODEL_ENV_VAR, FALLBACK_MODEL)

    llm = build_default_llm()

    assert isinstance(llm, FallbackLLM)


def test_build_default_llm_primary_uses_per_agent_models(monkeypatch):
    monkeypatch.setenv(FALLBACK_MODEL_ENV_VAR, FALLBACK_MODEL)

    llm = build_default_llm()

    assert (type(llm.primary), llm.primary.model) == (LLMClient, None)


def test_build_default_llm_fallback_is_openai_client_with_fallback_model(monkeypatch):
    monkeypatch.setenv(FALLBACK_MODEL_ENV_VAR, FALLBACK_MODEL)

    llm = build_default_llm()

    assert (type(llm.fallback), llm.fallback.model) == (OpenAIClient, FALLBACK_MODEL)


def test_build_default_llm_fallback_model_env_missing_raises_config_error(monkeypatch):
    monkeypatch.delenv(FALLBACK_MODEL_ENV_VAR, raising=False)

    with pytest.raises(LLMConfigError):
        build_default_llm()
