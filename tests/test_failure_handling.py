"""Unit tests for failure_handling: with_retry and is_temporary_error (fake sleep, no waiting)."""

import anthropic
import httpx2
import openai
import pytest

from underwriting_pipeline.credit_bureau import CreditBureauTimeoutError
from underwriting_pipeline.data_sources import SourceRecordNotFoundError
from underwriting_pipeline.failure_handling import (
    PermanentStepError,
    RetriesExhaustedError,
    is_temporary_error,
    with_retry,
)
from underwriting_pipeline.llm_client import LLMConfigError, LLMResponseError

RESULT = "credit report"


def _request() -> httpx2.Request:
    return httpx2.Request("POST", "https://example.invalid/v1/messages")


def _response(status_code: int) -> httpx2.Response:
    return httpx2.Response(status_code, request=_request())


def _status_error(error_class, status_code: int):
    return error_class("status error", response=_response(status_code), body=None)


TEMPORARY_ERRORS = [
    ("anthropic_timeout", lambda: anthropic.APITimeoutError(request=_request())),
    ("anthropic_connection", lambda: anthropic.APIConnectionError(request=_request())),
    ("anthropic_rate_limit", lambda: _status_error(anthropic.RateLimitError, 429)),
    ("anthropic_overloaded", lambda: _status_error(anthropic.OverloadedError, 529)),
    ("openai_timeout", lambda: openai.APITimeoutError(request=_request())),
    ("openai_connection", lambda: openai.APIConnectionError(request=_request())),
    ("openai_rate_limit", lambda: _status_error(openai.RateLimitError, 429)),
    ("openai_5xx", lambda: _status_error(openai.InternalServerError, 500)),
    ("llm_response_error", lambda: LLMResponseError("reply is not valid JSON")),
    ("credit_bureau_timeout", lambda: CreditBureauTimeoutError("credit bureau timed out")),
    ("builtin_timeout", lambda: TimeoutError("timed out")),
]

PERMANENT_ERRORS = [
    ("source_record_not_found", lambda: SourceRecordNotFoundError("no driving record")),
    ("value_error", lambda: ValueError("applicant has no license number")),
    ("llm_config_error", lambda: LLMConfigError("missing env var")),
    ("anthropic_authentication", lambda: _status_error(anthropic.AuthenticationError, 401)),
    ("openai_bad_request", lambda: _status_error(openai.BadRequestError, 400)),
]


class _FakeSleep:
    """Records each requested delay instead of waiting."""

    def __init__(self) -> None:
        self.delays: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


class _ScriptedOperation:
    """Operation fake: call N raises or returns ``outcomes[N - 1]``; records attempt numbers."""

    def __init__(self, *outcomes) -> None:
        self.outcomes = outcomes
        self.attempts: list[int] = []

    def __call__(self, attempt: int):
        self.attempts.append(attempt)
        outcome = self.outcomes[len(self.attempts) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _AttemptRecorder:
    """on_attempt spy: records (attempt number, error) for each failed attempt."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, Exception]] = []

    def __call__(self, attempt: int, error: Exception) -> None:
        self.calls.append((attempt, error))


def _retry(operation, sleep=None, on_attempt=None):
    return with_retry(
        operation,
        sleep=sleep if sleep is not None else _FakeSleep(),
        on_attempt=on_attempt,
    )


def _caught(operation, sleep=None, on_attempt=None) -> Exception:
    """Run with_retry and return the error it raised (fails the test if it raised none)."""
    try:
        _retry(operation, sleep, on_attempt)
    except (RetriesExhaustedError, PermanentStepError) as error:
        return error
    raise AssertionError("with_retry did not raise")


def _raised_type(call) -> type[BaseException] | None:
    """The type of error ``call()`` raises, or None if it returns."""
    try:
        call()
    except Exception as error:
        return type(error)
    return None


def _always_timing_out() -> _ScriptedOperation:
    return _ScriptedOperation(
        TimeoutError("attempt 1"), TimeoutError("attempt 2"), TimeoutError("attempt 3")
    )


# ---------- with_retry: success on the first attempt ----------


def test_with_retry_first_attempt_succeeds_returns_result():
    result = _retry(_ScriptedOperation(RESULT))

    assert result == RESULT


def test_with_retry_first_attempt_succeeds_does_not_sleep():
    sleep = _FakeSleep()

    _retry(_ScriptedOperation(RESULT), sleep)

    assert sleep.delays == []


def test_with_retry_first_attempt_succeeds_does_not_call_on_attempt():
    recorder = _AttemptRecorder()

    _retry(_ScriptedOperation(RESULT), on_attempt=recorder)

    assert recorder.calls == []


# ---------- with_retry: temporary error, then success ----------


def test_with_retry_temporary_error_then_success_returns_result():
    result = _retry(_ScriptedOperation(TimeoutError("attempt 1"), RESULT))

    assert result == RESULT


def test_with_retry_temporary_error_then_success_sleeps_one_second():
    sleep = _FakeSleep()

    _retry(_ScriptedOperation(TimeoutError("attempt 1"), RESULT), sleep)

    assert sleep.delays == [1.0]


def test_with_retry_temporary_error_then_success_reports_failed_attempt():
    error = TimeoutError("attempt 1")
    recorder = _AttemptRecorder()

    _retry(_ScriptedOperation(error, RESULT), on_attempt=recorder)

    assert recorder.calls == [(1, error)]


def test_with_retry_operation_receives_attempt_number():
    operation = _ScriptedOperation(TimeoutError("attempt 1"), TimeoutError("attempt 2"), RESULT)

    _retry(operation)

    assert operation.attempts == [1, 2, 3]


# ---------- with_retry: temporary error on every attempt ----------


def test_with_retry_always_temporary_raises_retries_exhausted_error():
    with pytest.raises(RetriesExhaustedError):
        _retry(_always_timing_out())


def test_with_retry_always_temporary_error_records_three_attempts():
    error = _caught(_always_timing_out())

    assert error.attempts == 3


def test_with_retry_always_temporary_calls_operation_three_times():
    operation = _always_timing_out()

    _caught(operation)

    assert operation.attempts == [1, 2, 3]


def test_with_retry_always_temporary_sleeps_one_then_two_seconds():
    sleep = _FakeSleep()

    _caught(_always_timing_out(), sleep)

    assert sleep.delays == [1.0, 2.0]


def test_with_retry_always_temporary_reports_every_failed_attempt():
    recorder = _AttemptRecorder()

    _caught(_always_timing_out(), on_attempt=recorder)

    assert [attempt for attempt, _ in recorder.calls] == [1, 2, 3]


def test_with_retry_always_temporary_chained_from_last_error():
    operation = _always_timing_out()

    error = _caught(operation)

    assert error.__cause__ is operation.outcomes[-1]


def test_with_retry_always_temporary_keeps_last_error():
    operation = _always_timing_out()

    error = _caught(operation)

    assert error.last_error is operation.outcomes[-1]


# ---------- with_retry: permanent error ----------


def test_with_retry_permanent_error_raises_permanent_step_error():
    with pytest.raises(PermanentStepError):
        _retry(_ScriptedOperation(ValueError("no license number")))


def test_with_retry_permanent_error_calls_operation_once():
    operation = _ScriptedOperation(ValueError("no license number"))

    _caught(operation)

    assert operation.attempts == [1]


def test_with_retry_permanent_error_does_not_sleep():
    sleep = _FakeSleep()

    _caught(_ScriptedOperation(ValueError("no license number")), sleep)

    assert sleep.delays == []


def test_with_retry_permanent_error_chained_from_original():
    original = ValueError("no license number")

    error = _caught(_ScriptedOperation(original))

    assert error.__cause__ is original


def test_with_retry_permanent_error_reports_the_attempt():
    original = ValueError("no license number")
    recorder = _AttemptRecorder()

    _caught(_ScriptedOperation(original), on_attempt=recorder)

    assert recorder.calls == [(1, original)]


# ---------- with_retry: invalid settings ----------


def test_with_retry_max_attempts_below_one_raises_value_error_without_calling_operation():
    operation = _ScriptedOperation(RESULT)

    raised = _raised_type(lambda: with_retry(operation, max_attempts=0, sleep=_FakeSleep()))

    assert (raised, operation.attempts) == (ValueError, [])


# ---------- is_temporary_error ----------


@pytest.mark.parametrize(
    "make_error", [make for _, make in TEMPORARY_ERRORS], ids=[name for name, _ in TEMPORARY_ERRORS]
)
def test_is_temporary_error_temporary_error_returns_true(make_error):
    assert is_temporary_error(make_error()) is True


@pytest.mark.parametrize(
    "make_error", [make for _, make in PERMANENT_ERRORS], ids=[name for name, _ in PERMANENT_ERRORS]
)
def test_is_temporary_error_permanent_error_returns_false(make_error):
    assert is_temporary_error(make_error()) is False
