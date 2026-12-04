"""Tracing: one JSON line per pipeline step in ``traces/<case_id>.jsonl`` (DESIGN.md §6).

``TraceRecord`` is one line. ``TraceWriter`` appends lines to a case's file. ``TracingLLM``
wraps the LLM protocol (decorator pattern): it writes no lines itself, but collects the model
actually used and the token usage of the calls made during a step, so the orchestrator can put
them on that step's line. ``TracingCreditBureau`` does the same for the credit bureau: it records
the last credit check (license number, tier, duration, error) for the ``credit_check`` line.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field, field_validator

from underwriting_pipeline.credit_bureau import CreditBureau, CreditReport
from underwriting_pipeline.llm_client import LLM, LLMResponse, Usage

TraceStatus = Literal["ok", "error", "escalated", "skipped"]


class TraceRecord(BaseModel):
    """One trace line: what a step read and wrote, which model it used, its cost and outcome."""

    trace_id: str
    case_id: str
    step: str
    agent: str
    model: str | None = None
    input_source: str
    input: Any = None
    output: Any = None
    timestamp: datetime
    duration_ms: float = Field(ge=0)
    tokens_in: int = Field(default=0, ge=0)
    tokens_out: int = Field(default=0, ge=0)
    cost_usd: float | None = None
    attempt: int = Field(default=1, ge=1)
    status: TraceStatus
    error: str | None = None

    @field_validator("duration_ms")
    @classmethod
    def _round_duration(cls, value: float) -> float:
        """Durations are kept to 1 decimal place (0.1 ms)."""
        return round(value, 1)

    @computed_field
    @property
    def tokens_used(self) -> int:
        return self.tokens_in + self.tokens_out


class TraceWriter:
    """Appends trace records as JSON lines to ``<directory>/<case_id>.jsonl``."""

    def __init__(self, directory: Path | str = "traces") -> None:
        self.directory = Path(directory)

    def path_for(self, case_id: str) -> Path:
        return self.directory / f"{case_id}.jsonl"

    def write(self, record: TraceRecord) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        with self.path_for(record.case_id).open("a", encoding="utf-8") as trace_file:
            trace_file.write(record.model_dump_json() + "\n")


class TracingLLM:
    """LLM wrapper that records the model and summed token usage of the current step's calls.

    Calls and responses pass through unchanged. ``start_step()`` clears what was recorded.
    """

    def __init__(self, inner: LLM) -> None:
        self.inner = inner
        self.step_model: str | None = None
        self.step_usage = Usage(tokens_in=0, tokens_out=0)

    def start_step(self) -> None:
        self.step_model = None
        self.step_usage = Usage(tokens_in=0, tokens_out=0)

    def complete[ParsedModel: BaseModel](
        self,
        *,
        agent_name: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type[ParsedModel],
    ) -> LLMResponse[ParsedModel]:
        response = self.inner.complete(
            agent_name=agent_name,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=response_model,
        )
        self.step_model = response.model
        self.step_usage = Usage(
            tokens_in=self.step_usage.tokens_in + response.usage.tokens_in,
            tokens_out=self.step_usage.tokens_out + response.usage.tokens_out,
        )
        return response


@dataclass(frozen=True)
class CreditCheck:
    """One credit bureau call: its input, tier (None on error), duration and error message."""

    license_number: str
    credit_tier: str | None
    duration_ms: float
    error: str | None = None


class TracingCreditBureau:
    """CreditBureau wrapper that times each call and records it as ``last_check``.

    Reports and errors pass through unchanged; an error is recorded, then re-raised.
    ``start_step()`` clears ``last_check``.
    """

    def __init__(self, inner: CreditBureau, clock: Callable[[], float]) -> None:
        self.inner = inner
        self.clock = clock
        self.last_check: CreditCheck | None = None

    def start_step(self) -> None:
        self.last_check = None

    def get_credit_report(self, license_number: str) -> CreditReport:
        started = self.clock()
        try:
            report = self.inner.get_credit_report(license_number)
        except Exception as error:
            duration_ms = (self.clock() - started) * 1000
            self.last_check = CreditCheck(license_number, None, duration_ms, str(error))
            raise
        duration_ms = (self.clock() - started) * 1000
        self.last_check = CreditCheck(license_number, report.credit_tier, duration_ms)
        return report
