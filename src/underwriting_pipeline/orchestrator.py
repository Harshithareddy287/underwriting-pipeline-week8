"""Orchestrator: runs one application through the fixed workflow, using the shared state store.

Each agent returns its own section; the orchestrator writes it to the CaseRecord with
``write_section`` (ownership enforced) and is the only code that sets ``status`` and
``escalation_reason``. Steps: intake -> enrichment -> risk scoring (which calls the credit
bureau) -> recommendation. Routing: an applicant with missing fields is escalated to a person,
enrichment and risk scoring are skipped, and recommendation still runs (it returns REFER without
the LLM); the case stays NEEDS_HUMAN_REVIEW. Every step writes one trace line (DESIGN.md §6):
``ok``, ``error`` (then the error propagates) or ``skipped``. Retry and escalation on errors come
with failure handling (branch 10).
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
from underwriting_pipeline.case_record import CaseRecord, CaseStatus, CaseStore
from underwriting_pipeline.credit_bureau import CreditBureau, MockCreditBureau
from underwriting_pipeline.data_sources import DataSources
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
    """Runs a case's steps and writes one trace line per step (plus a credit_check line)."""

    record: CaseRecord
    llm: TracingLLM
    credit_bureau: TracingCreditBureau
    trace_writer: TraceWriter
    clock: Callable[[], float]
    pricing: dict[str, Any]

    def run[Section: BaseModel](
        self,
        step: str,
        agent_name: str,
        input_source: str,
        step_input: Any,
        action: Callable[[], Section],
    ) -> Section:
        """Run ``action`` as one step: trace it ``ok``, or ``error`` and re-raise.

        If the step called the credit bureau, a ``credit_check`` line is written first and its
        time is taken out of the step's duration, so step durations add up.
        """
        self.llm.start_step()
        self.credit_bureau.start_step()
        started = self.clock()
        try:
            section = action()
        except Exception as error:
            duration_ms = self._finish_credit_check(started)
            self._write(
                step, agent_name, input_source, step_input, None, duration_ms, "error", error
            )
            raise
        duration_ms = self._finish_credit_check(started)
        output = section.model_dump(mode="json")
        self._write(step, agent_name, input_source, step_input, output, duration_ms, "ok", None)
        return section

    def skip(self, step: str, agent_name: str, input_source: str, reason: str) -> None:
        """Trace a step the orchestrator does not run, with the reason in ``error``."""
        self._write(step, agent_name, input_source, None, None, 0.0, "skipped", reason, llm=False)

    def _finish_credit_check(self, started: float) -> float:
        """Write the credit_check line if the step made one; return the step's own duration."""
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
            "ok" if check.error is None else "error",
            check.error,
            llm=False,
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
                attempt=1,
                status=status,
                error=error_message,
            )
        )
        logger.info(
            "pipeline_step",
            case_id=self.record.case_id,
            step=step,
            status=status,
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
) -> CaseRecord:
    """Run one application through the four agents; trace each step, save and return the case.

    ``llm=None`` uses ``build_default_llm()``; ``sources=None`` lets enrichment use its default
    sources; ``credit_bureau=None`` uses ``MockCreditBureau()``; ``store=None`` saves to
    ``cases/``; ``trace_writer=None`` writes to ``traces/``; ``clock`` (seconds, default
    ``time.perf_counter``) times each step and the credit check; ``pricing=None`` loads
    ``config/pricing.json`` for each line's ``cost_usd``. The case ends COMPLETED, or
    NEEDS_HUMAN_REVIEW with ``escalation_reason`` when intake reports missing fields (enrichment,
    credit check and risk scoring are then traced as skipped; recommendation returns REFER).
    Errors are traced and propagate.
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
    )
    record = tracer.record

    applicant = tracer.run(
        "intake",
        "intake_agent",
        "raw_application",
        raw_application,
        lambda: intake_agent(raw_application, llm=tracer.llm),
    )
    record.write_section("intake_agent", "applicant", applicant)
    if applicant.missing_fields:
        reason = "missing fields: " + ", ".join(applicant.missing_fields)
        record.escalate(reason)
        tracer.skip("enrichment", "enrichment_agent", "case_record.applicant", reason)
        tracer.skip("credit_check", "credit_bureau", "credit_bureau_api", reason)
        tracer.skip("risk_scoring", "risk_scoring_agent", "case_record", reason)
    else:
        enrichment = tracer.run(
            "enrichment",
            "enrichment_agent",
            "case_record.applicant",
            applicant.model_dump(mode="json"),
            lambda: enrichment_agent(applicant, llm=tracer.llm, sources=sources),
        )
        record.write_section("enrichment_agent", "enrichment", enrichment)

        risk = tracer.run(
            "risk_scoring",
            "risk_scoring_agent",
            "case_record",
            {
                "applicant": applicant.model_dump(mode="json"),
                "enrichment": enrichment.model_dump(mode="json"),
            },
            lambda: risk_scoring_agent(
                applicant, enrichment, llm=tracer.llm, credit_bureau=tracer.credit_bureau
            ),
        )
        record.write_section("risk_scoring_agent", "risk", risk)

    status = record.status
    decision = tracer.run(
        "recommendation",
        "recommendation_agent",
        "case_record",
        {
            "applicant": applicant.model_dump(mode="json"),
            "enrichment": _section_json(record.enrichment),
            "risk": _section_json(record.risk),
            "status": status.value,
        },
        lambda: recommendation_agent(
            applicant, record.enrichment, record.risk, status, llm=tracer.llm
        ),
    )
    record.write_section("recommendation_agent", "decision", decision)

    if record.status != CaseStatus.NEEDS_HUMAN_REVIEW:
        record.status = CaseStatus.COMPLETED
    store.save(record)
    return record
