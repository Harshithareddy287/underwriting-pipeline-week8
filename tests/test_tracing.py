"""Unit tests for tracing: TraceRecord, TraceWriter and the tracing wrappers (fakes only)."""

import json
from contextlib import suppress
from datetime import UTC, datetime

import pytest

from underwriting_pipeline.case_record import Applicant
from underwriting_pipeline.credit_bureau import CreditBureauTimeoutError, CreditReport
from underwriting_pipeline.llm_client import (
    FakeLLMClient,
    LLMCall,
    LLMResponse,
    LLMResponseError,
    Usage,
)
from underwriting_pipeline.model_fallback import FallbackLLM
from underwriting_pipeline.tracing import (
    TraceRecord,
    TraceWriter,
    TracingCreditBureau,
    TracingLLM,
)

CASE_ID = "APP-001"
FALLBACK_MODEL = "claude-sonnet-4-6"
LICENSE_NUMBER = "TX-D1000001"
CREDIT_REPORT = CreditReport(credit_tier="good")
TIMEOUT_MESSAGE = "Credit bureau timed out"

# DESIGN.md §6: every trace line carries exactly these fields.
TRACE_FIELDS = {
    "trace_id",
    "case_id",
    "step",
    "agent",
    "model",
    "input_source",
    "input",
    "output",
    "timestamp",
    "duration_ms",
    "tokens_in",
    "tokens_out",
    "tokens_used",
    "cost_usd",
    "attempt",
    "status",
    "error",
}

APPLICANT = Applicant(full_name="Jane Doe", license_number="TX-D1000001")
CALL = {
    "agent_name": "intake_agent",
    "system_prompt": "system prompt",
    "user_prompt": "user prompt",
    "response_model": Applicant,
}


def _trace_record(**overrides) -> TraceRecord:
    fields = {
        "trace_id": "trace-1",
        "case_id": CASE_ID,
        "step": "intake",
        "agent": "intake_agent",
        "model": "claude-sonnet-5",
        "input_source": "raw_application",
        "input": {"application_id": CASE_ID},
        "output": {"full_name": "Jane Doe"},
        "timestamp": datetime(2026, 12, 3, 9, 0, tzinfo=UTC),
        "duration_ms": 250.0,
        "tokens_in": 100,
        "tokens_out": 20,
        "attempt": 1,
        "status": "ok",
    }
    return TraceRecord(**{**fields, **overrides})


def _trace_lines(directory) -> list[dict]:
    text = (directory / f"{CASE_ID}.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def _fake_inner_llm(**usage) -> FakeLLMClient:
    return FakeLLMClient(
        responses={"intake_agent": APPLICANT},
        usage=Usage(**usage) if usage else Usage(tokens_in=100, tokens_out=20),
        model="claude-sonnet-5",
    )


class _StubLLM:
    """Returns one fixed LLMResponse, so the test can check it comes back unchanged."""

    def __init__(self, response: LLMResponse) -> None:
        self.response = response

    def complete(self, **_):
        return self.response


class _FakeClock:
    """Monotonic clock in seconds that moves 0.25 s per call."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        self.now += 0.25
        return self.now


class _SpyCreditBureau:
    """Returns CREDIT_REPORT and records each license number."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def get_credit_report(self, license_number):
        self.calls.append(license_number)
        return CREDIT_REPORT


class _TimingOutCreditBureau:
    """Always times out."""

    def get_credit_report(self, license_number):
        raise CreditBureauTimeoutError(TIMEOUT_MESSAGE)


def _tracing_credit_bureau(inner):
    return TracingCreditBureau(inner, clock=_FakeClock())


def _timed_out_check():
    """Run one timed-out credit check through TracingCreditBureau; return what it recorded."""
    credit_bureau = _tracing_credit_bureau(_TimingOutCreditBureau())
    with suppress(CreditBureauTimeoutError):
        credit_bureau.get_credit_report(LICENSE_NUMBER)
    return credit_bureau.last_check


class _FailingLLM:
    """Primary model that always fails with a temporary error, so FallbackLLM falls back."""

    def complete(self, **_):
        raise LLMResponseError("primary reply was not valid JSON")


# ---------- TraceRecord ----------


def test_trace_record_tokens_used_is_tokens_in_plus_tokens_out():
    record = _trace_record(tokens_in=100, tokens_out=20)

    assert record.tokens_used == 120


def test_trace_record_duration_ms_rounded_to_one_decimal():
    record = _trace_record(duration_ms=123.456)

    assert record.duration_ms == pytest.approx(123.5)


def test_trace_record_cost_usd_defaults_to_none():
    record = _trace_record()

    assert record.cost_usd is None


def test_trace_record_error_defaults_to_none():
    record = _trace_record()

    assert record.error is None


# ---------- TraceWriter ----------


def test_trace_writer_two_records_writes_two_json_lines_in_order(tmp_path):
    writer = TraceWriter(tmp_path)

    writer.write(_trace_record(step="intake"))
    writer.write(_trace_record(step="enrichment"))

    assert [line["step"] for line in _trace_lines(tmp_path)] == ["intake", "enrichment"]


def test_trace_writer_new_writer_appends_without_overwriting(tmp_path):
    TraceWriter(tmp_path).write(_trace_record(step="intake"))

    TraceWriter(tmp_path).write(_trace_record(step="enrichment"))

    assert [line["step"] for line in _trace_lines(tmp_path)] == ["intake", "enrichment"]


def test_trace_writer_line_has_exactly_the_design_fields(tmp_path):
    writer = TraceWriter(tmp_path)

    writer.write(_trace_record())

    assert set(_trace_lines(tmp_path)[0]) == TRACE_FIELDS


def test_trace_writer_line_includes_tokens_used(tmp_path):
    writer = TraceWriter(tmp_path)

    writer.write(_trace_record(tokens_in=100, tokens_out=20))

    assert _trace_lines(tmp_path)[0]["tokens_used"] == 120


def test_trace_writer_missing_directory_is_created(tmp_path):
    writer = TraceWriter(tmp_path / "traces")

    writer.write(_trace_record())

    assert (tmp_path / "traces" / f"{CASE_ID}.jsonl").exists()


# ---------- TracingLLM: pass-through ----------


def test_tracing_llm_passes_call_to_inner_unchanged():
    inner = _fake_inner_llm()
    tracing_llm = TracingLLM(inner)

    tracing_llm.complete(**CALL)

    assert inner.calls == [LLMCall(**CALL)]


def test_tracing_llm_returns_inner_response_unchanged():
    response = LLMResponse(
        parsed=APPLICANT, usage=Usage(tokens_in=1, tokens_out=2), model="claude-sonnet-5"
    )
    tracing_llm = TracingLLM(_StubLLM(response))

    result = tracing_llm.complete(**CALL)

    assert result is response


# ---------- TracingLLM: model and usage for the step's line ----------


def test_tracing_llm_reports_model_of_inner_response():
    tracing_llm = TracingLLM(_fake_inner_llm())

    tracing_llm.complete(**CALL)

    assert tracing_llm.step_model == "claude-sonnet-5"


def test_tracing_llm_reports_usage_of_inner_response():
    tracing_llm = TracingLLM(_fake_inner_llm(tokens_in=100, tokens_out=20))

    tracing_llm.complete(**CALL)

    assert tracing_llm.step_usage == Usage(tokens_in=100, tokens_out=20)


def test_tracing_llm_two_calls_in_one_step_sums_usage():
    tracing_llm = TracingLLM(_fake_inner_llm(tokens_in=100, tokens_out=20))

    tracing_llm.complete(**CALL)
    tracing_llm.complete(**CALL)

    assert tracing_llm.step_usage == Usage(tokens_in=200, tokens_out=40)


def test_tracing_llm_start_step_resets_usage():
    tracing_llm = TracingLLM(_fake_inner_llm())
    tracing_llm.complete(**CALL)

    tracing_llm.start_step()

    assert tracing_llm.step_usage == Usage(tokens_in=0, tokens_out=0)


def test_tracing_llm_start_step_resets_model():
    tracing_llm = TracingLLM(_fake_inner_llm())
    tracing_llm.complete(**CALL)

    tracing_llm.start_step()

    assert tracing_llm.step_model is None


def test_tracing_llm_with_fallback_llm_reports_fallback_model():
    fallback = FakeLLMClient(responses={"intake_agent": APPLICANT}, model=FALLBACK_MODEL)
    tracing_llm = TracingLLM(FallbackLLM(_FailingLLM(), fallback))

    tracing_llm.complete(**CALL)

    assert tracing_llm.step_model == FALLBACK_MODEL


# ---------- TracingCreditBureau ----------


def test_tracing_credit_bureau_passes_license_number_to_inner():
    inner = _SpyCreditBureau()
    credit_bureau = _tracing_credit_bureau(inner)

    credit_bureau.get_credit_report(LICENSE_NUMBER)

    assert inner.calls == [LICENSE_NUMBER]


def test_tracing_credit_bureau_returns_inner_report_unchanged():
    credit_bureau = _tracing_credit_bureau(_SpyCreditBureau())

    report = credit_bureau.get_credit_report(LICENSE_NUMBER)

    assert report is CREDIT_REPORT


def test_tracing_credit_bureau_records_license_number():
    credit_bureau = _tracing_credit_bureau(_SpyCreditBureau())

    credit_bureau.get_credit_report(LICENSE_NUMBER)

    assert credit_bureau.last_check.license_number == LICENSE_NUMBER


def test_tracing_credit_bureau_records_credit_tier():
    credit_bureau = _tracing_credit_bureau(_SpyCreditBureau())

    credit_bureau.get_credit_report(LICENSE_NUMBER)

    assert credit_bureau.last_check.credit_tier == "good"


def test_tracing_credit_bureau_records_duration_from_clock():
    credit_bureau = _tracing_credit_bureau(_SpyCreditBureau())

    credit_bureau.get_credit_report(LICENSE_NUMBER)

    assert credit_bureau.last_check.duration_ms == pytest.approx(250.0)


def test_tracing_credit_bureau_success_records_no_error():
    credit_bureau = _tracing_credit_bureau(_SpyCreditBureau())

    credit_bureau.get_credit_report(LICENSE_NUMBER)

    assert credit_bureau.last_check.error is None


def test_tracing_credit_bureau_timeout_propagates():
    credit_bureau = _tracing_credit_bureau(_TimingOutCreditBureau())

    with pytest.raises(CreditBureauTimeoutError):
        credit_bureau.get_credit_report(LICENSE_NUMBER)


def test_tracing_credit_bureau_timeout_records_error_message():
    check = _timed_out_check()

    assert check.error == TIMEOUT_MESSAGE


def test_tracing_credit_bureau_timeout_records_no_credit_tier():
    check = _timed_out_check()

    assert check.credit_tier is None


def test_tracing_credit_bureau_start_step_clears_last_check():
    credit_bureau = _tracing_credit_bureau(_SpyCreditBureau())
    credit_bureau.get_credit_report(LICENSE_NUMBER)

    credit_bureau.start_step()

    assert credit_bureau.last_check is None
