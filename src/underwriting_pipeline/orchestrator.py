"""Orchestrator: runs one application through the fixed workflow, using the shared state store.

Each agent returns its own section; the orchestrator writes it to the CaseRecord with
``write_section`` (ownership enforced) and is the only code that sets ``status`` and
``escalation_reason``. Steps: intake -> enrichment -> risk scoring (which calls the credit
bureau) -> recommendation. Routing: an applicant with missing fields is escalated to a person,
enrichment and risk scoring are skipped, and recommendation still runs (it returns REFER without
the LLM); the case stays NEEDS_HUMAN_REVIEW.

Failure handling (DESIGN.md §7): each step runs through ``with_retry`` (3 attempts, waits 1 s then
2 s; permanent errors are not retried). Every attempt writes one trace line (DESIGN.md §6) with
its attempt number: ``ok``, ``error`` for a failed attempt that is retried, or ``escalated`` for
the last failed attempt. A failure inside the credit bureau writes only the ``credit_check``
line. When a step gives up, the case is escalated ("<step> failed after <n> attempt(s): <error>"),
the later steps are traced as ``skipped`` with that reason, and recommendation still runs (REFER
without the LLM). If recommendation itself gives up, the decision stays None. Step failures never
propagate out of ``run_case``.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import structlog
from pydantic import BaseModel

from underwriting_pipeline.agents.enrichment_agent import enrichment_agent
from underwriting_pipeline.agents.intake_agent import intake_agent
from underwriting_pipeline.agents.recommendation_agent import recommendation_agent
from underwriting_pipeline.agents.risk_scoring_agent import risk_scoring_agent
from underwriting_pipeline.case_record import (
    Applicant,
    CaseRecord,
    CaseStatus,
    CaseStore,
    Enrichment,
)
from underwriting_pipeline.credit_bureau import CreditBureau, MockCreditBureau
from underwriting_pipeline.data_sources import DataSources
from underwriting_pipeline.failure_handling import (
    DEFAULT_MAX_ATTEMPTS,
    PermanentStepError,
    RetriesExhaustedError,
    is_temporary_error,
    with_retry,
)
from underwriting_pipeline.llm_client import LLM, LLMClient
from underwriting_pipeline.model_fallback import FallbackLLM, fallback_model_name
from underwriting_pipeline.openai_client import OpenAIClient
from underwriting_pipeline.pricing import cost_usd, load_pricing
from underwriting_pipeline.tracing import (
    TraceRecord,
    TraceStatus,
    TraceWriter,
    TracingCreditBureau,
    TracingLLM,
)

logger = structlog.get_logger(__name__)


def build_default_llm() -> FallbackLLM:
    """Real LLM for a run: per-agent models, falling back to UNDERWRITING_MODEL_FALLBACK.

    Raises LLMConfigError when the fallback model env var is missing (fail fast, before any case).
    """
    return FallbackLLM(LLMClient(), OpenAIClient(model=fallback_model_name()))


@dataclass
class _StepTracer:
    """Runs a case's steps with retries and writes one trace line per attempt."""

    record: CaseRecord
    llm: TracingLLM
    credit_bureau: TracingCreditBureau
    trace_writer: TraceWriter
    clock: Callable[[], float]
    pricing: dict[str, Any]
    sleep: Callable[[float], None]
    failed_step: str | None = None

    def run_with_retries[Section: BaseModel](
        self,
        step: str,
        agent_name: str,
        input_source: str,
        step_input: Any,
        action: Callable[[], Section],
    ) -> Section | None:
        """Run ``action`` through ``with_retry``; on giving up, escalate the case, return None."""
        try:
            return with_retry(
                lambda attempt: self.run(
                    step, agent_name, input_source, step_input, action, attempt
                ),
                sleep=self.sleep,
            )
        except RetriesExhaustedError as failure:
            attempts, last_error = failure.attempts, failure.last_error
        except PermanentStepError as failure:
            attempts, last_error = failure.attempt, failure.error
        self.record.escalate(f"{self.failed_step} failed after {attempts} attempt(s): {last_error}")
        return None

    def run[Section: BaseModel](
        self,
        step: str,
        agent_name: str,
        input_source: str,
        step_input: Any,
        action: Callable[[], Section],
        attempt: int = 1,
    ) -> Section:
        """Run one attempt of a step: trace it ``ok``, or ``error``/``escalated`` and re-raise.

        A failed attempt is ``escalated`` when it will not be retried (the last attempt, or a
        permanent error). If the step called the credit bureau, a ``credit_check`` line is
        written first and its time is taken out of the step's duration, so step durations add
        up; if the credit bureau itself failed, only the ``credit_check`` line is written.
        """
        self.llm.start_step()
        self.credit_bureau.start_step()
        started = self.clock()
        try:
            section = action()
        except Exception as error:
            final = attempt >= DEFAULT_MAX_ATTEMPTS or not is_temporary_error(error)
            status: TraceStatus = "escalated" if final else "error"
            duration_ms = self._finish_credit_check(started, attempt, status)
            check = self.credit_bureau.last_check
            if check is not None and check.error is not None:
                self.failed_step = "credit_check"
            else:
                self.failed_step = step
                self._write(
                    step,
                    agent_name,
                    input_source,
                    step_input,
                    None,
                    duration_ms,
                    status,
                    error,
                    attempt=attempt,
                )
            raise
        duration_ms = self._finish_credit_check(started, attempt, "error")
        output = section.model_dump(mode="json")
        self._write(
            step,
            agent_name,
            input_source,
            step_input,
            output,
            duration_ms,
            "ok",
            None,
            attempt=attempt,
        )
        return section

    def skip(self, step: str, agent_name: str, input_source: str, reason: str) -> None:
        """Trace a step the orchestrator does not run, with the reason in ``error``."""
        self._write(step, agent_name, input_source, None, None, 0.0, "skipped", reason, llm=False)

    def _finish_credit_check(
        self, started: float, attempt: int, failed_status: TraceStatus
    ) -> float:
        """Write the credit_check line if the step made one; return the step's own duration.

        The line is ``ok``, or ``failed_status`` if the credit bureau failed.
        """
        duration_ms = (self.clock() - started) * 1000
        check = self.credit_bureau.last_check
        if check is None:
            return duration_ms
        self._write(
            "credit_check",
            "credit_bureau",
            "credit_bureau_api",
            check.license_number,
            check.credit_tier,
            check.duration_ms,
            "ok" if check.error is None else failed_status,
            check.error,
            llm=False,
            attempt=attempt,
        )
        return duration_ms - check.duration_ms

    def _write(
        self,
        step: str,
        agent_name: str,
        input_source: str,
        step_input: Any,
        output: Any,
        duration_ms: float,
        status: TraceStatus,
        error: Exception | str | None,
        *,
        llm: bool = True,
        attempt: int = 1,
    ) -> None:
        """Write one trace line; ``llm=False`` leaves out the model and tokens (no LLM call).

        ``cost_usd`` comes from the line's model and tokens; an unknown model gives None and a
        warning (the case goes on).
        """
        error_message = str(error) if error is not None else None
        model = self.llm.step_model if llm else None
        tokens_in = self.llm.step_usage.tokens_in if llm else 0
        tokens_out = self.llm.step_usage.tokens_out if llm else 0
        cost = cost_usd(self.pricing, model, tokens_in, tokens_out)
        if cost is None:
            logger.warning("pricing_unknown_model", model=model, case_id=self.record.case_id)
        self.trace_writer.write(
            TraceRecord(
                trace_id=self.record.trace_id,
                case_id=self.record.case_id,
                step=step,
                agent=agent_name,
                model=model,
                input_source=input_source,
                input=step_input,
                output=output,
                timestamp=datetime.now(UTC),
                duration_ms=duration_ms,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cost_usd=cost,
                attempt=attempt,
                status=status,
                error=error_message,
            )
        )
        logger.info(
            "pipeline_step",
            case_id=self.record.case_id,
            step=step,
            status=status,
            attempt=attempt,
            duration_ms=duration_ms,
            error=error_message,
        )


def _section_json(section: BaseModel | None) -> dict[str, Any] | None:
    """A case section as JSON-ready data for a trace line, or None if it is not written."""
    return section.model_dump(mode="json") if section is not None else None


def run_case(
    raw_application: dict[str, Any],
    *,
    llm: LLM | None = None,
    sources: DataSources | None = None,
    store: CaseStore | None = None,
    trace_writer: TraceWriter | None = None,
    clock: Callable[[], float] | None = None,
    credit_bureau: CreditBureau | None = None,
    pricing: dict[str, Any] | None = None,
    sleep: Callable[[float], None] | None = None,
) -> CaseRecord:
    """Run one application through the four agents; trace each step, save and return the case.

    ``llm=None`` uses ``build_default_llm()``; ``sources=None`` lets enrichment use its default
    sources; ``credit_bureau=None`` uses ``MockCreditBureau()``; ``store=None`` saves to
    ``cases/``; ``trace_writer=None`` writes to ``traces/``; ``clock`` (seconds, default
    ``time.perf_counter``) times each step and the credit check; ``pricing=None`` loads
    ``config/pricing.json`` for each line's ``cost_usd``; ``sleep`` (default ``time.sleep``)
    waits between retries. The case ends COMPLETED, or NEEDS_HUMAN_REVIEW with
    ``escalation_reason`` when intake reports missing fields or a step gives up after its
    retries (later steps are then traced as skipped; recommendation returns REFER). Step
    failures are traced, not raised.
    """
    store = store if store is not None else CaseStore()
    clock = clock if clock is not None else time.perf_counter
    tracer = _StepTracer(
        record=CaseRecord(
            case_id=raw_application["application_id"],
            raw_application=raw_application,
            status=CaseStatus.IN_PROGRESS,
        ),
        llm=TracingLLM(llm if llm is not None else build_default_llm()),
        credit_bureau=TracingCreditBureau(
            credit_bureau if credit_bureau is not None else MockCreditBureau(), clock=clock
        ),
        trace_writer=trace_writer if trace_writer is not None else TraceWriter("traces"),
        clock=clock,
        pricing=pricing if pricing is not None else load_pricing(),
        sleep=sleep if sleep is not None else time.sleep,
    )
    record = tracer.record

    def skip_steps(*steps: tuple[str, str, str]) -> None:
        for step, agent_name, input_source in steps:
            tracer.skip(step, agent_name, input_source, record.escalation_reason)

    enrichment_step = ("enrichment", "enrichment_agent", "case_record.applicant")
    credit_check_step = ("credit_check", "credit_bureau", "credit_bureau_api")
    risk_scoring_step = ("risk_scoring", "risk_scoring_agent", "case_record")

    applicant = tracer.run_with_retries(
        "intake",
        "intake_agent",
        "raw_application",
        raw_application,
        lambda: intake_agent(raw_application, llm=tracer.llm),
    )
    if applicant is None:
        skip_steps(enrichment_step, credit_check_step, risk_scoring_step)
    else:
        record.write_section("intake_agent", "applicant", applicant)
    if applicant is not None and applicant.missing_fields:
        record.escalate("missing fields: " + ", ".join(applicant.missing_fields))
        skip_steps(enrichment_step, credit_check_step, risk_scoring_step)
    elif applicant is not None:
        enrichment = tracer.run_with_retries(
            *enrichment_step,
            applicant.model_dump(mode="json"),
            lambda: enrichment_agent(applicant, llm=tracer.llm, sources=sources),
        )
        if enrichment is None:
            skip_steps(credit_check_step, risk_scoring_step)
        else:
            record.write_section("enrichment_agent", "enrichment", enrichment)
            _run_risk_scoring(tracer, applicant, enrichment, risk_scoring_step)

    status = record.status
    decision = tracer.run_with_retries(
        "recommendation",
        "recommendation_agent",
        "case_record",
        {
            "applicant": _section_json(applicant),
            "enrichment": _section_json(record.enrichment),
            "risk": _section_json(record.risk),
            "status": status.value,
        },
        lambda: recommendation_agent(
            applicant, record.enrichment, record.risk, status, llm=tracer.llm
        ),
    )
    if decision is not None:
        record.write_section("recommendation_agent", "decision", decision)

    if record.status != CaseStatus.NEEDS_HUMAN_REVIEW:
        record.status = CaseStatus.COMPLETED
    store.save(record)
    return record


def _run_risk_scoring(
    tracer: _StepTracer,
    applicant: Applicant,
    enrichment: Enrichment,
    risk_scoring_step: tuple[str, str, str],
) -> None:
    """Run risk scoring (with the credit check); skip its line if the credit bureau gave up."""
    record = tracer.record
    risk = tracer.run_with_retries(
        *risk_scoring_step,
        {
            "applicant": applicant.model_dump(mode="json"),
            "enrichment": enrichment.model_dump(mode="json"),
        },
        lambda: risk_scoring_agent(
            applicant, enrichment, llm=tracer.llm, credit_bureau=tracer.credit_bureau
        ),
    )
    if risk is not None:
        record.write_section("risk_scoring_agent", "risk", risk)
    elif tracer.failed_step == "credit_check":
        tracer.skip(*risk_scoring_step, record.escalation_reason)
