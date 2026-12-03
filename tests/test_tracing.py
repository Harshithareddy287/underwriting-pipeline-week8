"""Unit tests for tracing: TraceRecord, TraceWriter and TracingLLM (fakes and tmp_path only)."""

import json
from datetime import UTC, datetime

from underwriting_pipeline.case_record import Applicant
from underwriting_pipeline.llm_client import (
    FakeLLMClient,
    LLMCall,
    LLMResponse,
    LLMResponseError,
    Usage,
)
from underwriting_pipeline.model_fallback import FallbackLLM
from underwriting_pipeline.tracing import TraceRecord, TraceWriter, TracingLLM

CASE_ID = "APP-001"
FALLBACK_MODEL = "claude-sonnet-4-6"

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


class _FailingLLM:
    """Primary model that always fails with a temporary error, so FallbackLLM falls back."""

    def complete(self, **_):
        raise LLMResponseError("primary reply was not valid JSON")


# ---------- TraceRecord ----------


def test_trace_record_tokens_used_is_tokens_in_plus_tokens_out():
    record = _trace_record(tokens_in=100, tokens_out=20)

    assert record.tokens_used == 120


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
