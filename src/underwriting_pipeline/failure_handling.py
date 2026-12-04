"""Retry for external calls: temporary errors are retried, permanent ones are not (DESIGN.md §7).

``with_retry`` gives an operation up to 3 attempts, waiting 1 s then 2 s between them. The sleep
is injectable, so unit tests never wait. ``on_attempt`` is called for every failed attempt, so
callers (the tracing wrappers) can write one trace line per attempt.

Temporary: timeouts, connection errors, rate limits and 5xx/overloaded errors from both SDKs,
``LLMResponseError`` (invalid reply), ``CreditBureauTimeoutError`` and the built-in
``TimeoutError``. Everything else is permanent and is raised at once.
"""

import time
from collections.abc import Callable, Sequence

import anthropic
import openai

from underwriting_pipeline.credit_bureau import CreditBureauTimeoutError
from underwriting_pipeline.llm_client import LLMResponseError

TEMPORARY_ERROR_TYPES: tuple[type[BaseException], ...] = (
    anthropic.APITimeoutError,
    anthropic.APIConnectionError,
    anthropic.RateLimitError,
    anthropic.InternalServerError,
    anthropic.OverloadedError,
    openai.APITimeoutError,
    openai.APIConnectionError,
    openai.RateLimitError,
    openai.InternalServerError,
    LLMResponseError,
    CreditBureauTimeoutError,
    TimeoutError,
)

DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_DELAYS_SECONDS = (1.0, 2.0)


class RetriesExhaustedError(Exception):
    """Every attempt failed with a temporary error. Chained from the last error."""

    def __init__(self, attempts: int, last_error: BaseException) -> None:
        super().__init__(f"Gave up after {attempts} attempts: {last_error}")
        self.attempts = attempts
        self.last_error = last_error


class PermanentStepError(Exception):
    """A permanent error (not worth retrying) on the given attempt. Chained from the error."""

    def __init__(self, attempt: int, error: BaseException) -> None:
        super().__init__(f"Permanent error on attempt {attempt}: {error}")
        self.attempt = attempt
        self.error = error


def is_temporary_error(error: BaseException) -> bool:
    """True if ``error`` is worth retrying (see TEMPORARY_ERROR_TYPES)."""
    return isinstance(error, TEMPORARY_ERROR_TYPES)


def with_retry[Result](
    operation: Callable[[int], Result],
    *,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    delays: Sequence[float] = DEFAULT_DELAYS_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
    on_attempt: Callable[[int, Exception], None] | None = None,
) -> Result:
    """Call ``operation(attempt)`` until it succeeds, retrying temporary errors.

    Returns the first successful result. A permanent error raises PermanentStepError at once
    (no wait); a temporary error on the last attempt raises RetriesExhaustedError. Between
    attempts it waits ``delays[attempt - 1]`` seconds.
    """
    for attempt in range(1, max_attempts + 1):
        try:
            return operation(attempt)
        except Exception as error:
            if on_attempt is not None:
                on_attempt(attempt, error)
            if not is_temporary_error(error):
                raise PermanentStepError(attempt, error) from error
            if attempt == max_attempts:
                raise RetriesExhaustedError(attempt, error) from error
            sleep(delays[attempt - 1])
    raise ValueError(f"max_attempts must be at least 1, got {max_attempts}")
