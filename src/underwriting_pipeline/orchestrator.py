"""Orchestrator: runs one application through the fixed workflow, using the shared state store.

Each agent returns its own section; the orchestrator writes it to the CaseRecord with
``write_section`` (ownership enforced) and is the only code that sets ``status`` and
``escalation_reason``. Current steps: intake -> enrichment. Routing: an applicant with missing
fields is escalated to a person and the later steps are skipped. Every step writes one trace line
(DESIGN.md §6): ``ok``, ``error`` (then the error propagates) or ``skipped``. Retry and
escalation on errors come with failure handling (branch 10).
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
from underwriting_pipeline.case_record import CaseRecord, CaseStatus, CaseStore
from underwriting_pipeline.data_sources import DataSources
from underwriting_pipeline.llm_client import LLM, LLMClient
from underwriting_pipeline.model_fallback import FallbackLLM, fallback_model_name
from underwriting_pipeline.tracing import TraceRecord, TraceStatus, TraceWriter, TracingLLM

logger = structlog.get_logger(__name__)


def build_default_llm() -> FallbackLLM:
    """Real LLM for a run: per-agent models, falling back to UNDERWRITING_MODEL_FALLBACK.

    Raises LLMConfigError when the fallback model env var is missing (fail fast, before any case).
    """
    return FallbackLLM(LLMClient(), LLMClient(model=fallback_model_name()))


@dataclass
class _StepTracer:
    """Runs a case's steps and writes one trace line per step."""

    record: CaseRecord
    llm: TracingLLM
    trace_writer: TraceWriter
    clock: Callable[[], float]

    def run[Section: BaseModel](
        self,
        step: str,
        agent_name: str,
        input_source: str,
        step_input: Any,
        action: Callable[[], Section],
    ) -> Section:
        """Run ``action`` as one step: trace it ``ok``, or ``error`` and re-raise."""
        self.llm.start_step()
        started = self.clock()
        try:
            section = action()
        except Exception as error:
            duration_ms = (self.clock() - started) * 1000
            self._write(
                step, agent_name, input_source, step_input, None, duration_ms, "error", error
            )
            raise
        duration_ms = (self.clock() - started) * 1000
        output = section.model_dump(mode="json")
        self._write(step, agent_name, input_source, step_input, output, duration_ms, "ok", None)
        return section

    def skip(self, step: str, agent_name: str, input_source: str, reason: str) -> None:
        """Trace a step the orchestrator does not run, with the reason in ``error``."""
        self.llm.start_step()
        self._write(step, agent_name, input_source, None, None, 0.0, "skipped", reason)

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
    ) -> None:
        error_message = str(error) if error is not None else None
        self.trace_writer.write(
            TraceRecord(
                trace_id=self.record.trace_id,
                case_id=self.record.case_id,
                step=step,
                agent=agent_name,
                model=self.llm.step_model,
                input_source=input_source,
                input=step_input,
                output=output,
                timestamp=datetime.now(UTC),
                duration_ms=duration_ms,
                tokens_in=self.llm.step_usage.tokens_in,
                tokens_out=self.llm.step_usage.tokens_out,
                cost_usd=None,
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


def run_case(
    raw_application: dict[str, Any],
    *,
    llm: LLM | None = None,
    sources: DataSources | None = None,
    store: CaseStore | None = None,
    trace_writer: TraceWriter | None = None,
    clock: Callable[[], float] | None = None,
) -> CaseRecord:
    """Run one application through intake and enrichment, trace each step, save and return it.

    ``llm=None`` uses ``build_default_llm()``; ``sources=None`` lets enrichment use its default
    sources; ``store=None`` saves to ``cases/``; ``trace_writer=None`` writes to ``traces/``;
    ``clock`` (seconds, default ``time.perf_counter``) times each step. The case ends COMPLETED,
    or NEEDS_HUMAN_REVIEW with ``escalation_reason`` when intake reports missing fields
    (enrichment is then traced as skipped). Agent errors are traced and propagate.
    """
    store = store if store is not None else CaseStore()
    tracer = _StepTracer(
        record=CaseRecord(
            case_id=raw_application["application_id"],
            raw_application=raw_application,
            status=CaseStatus.IN_PROGRESS,
        ),
        llm=TracingLLM(llm if llm is not None else build_default_llm()),
        trace_writer=trace_writer if trace_writer is not None else TraceWriter("traces"),
        clock=clock if clock is not None else time.perf_counter,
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
        store.save(record)
        return record

    enrichment = tracer.run(
        "enrichment",
        "enrichment_agent",
        "case_record.applicant",
        applicant.model_dump(mode="json"),
        lambda: enrichment_agent(applicant, llm=tracer.llm, sources=sources),
    )
    record.write_section("enrichment_agent", "enrichment", enrichment)

    record.status = CaseStatus.COMPLETED
    store.save(record)
    return record
