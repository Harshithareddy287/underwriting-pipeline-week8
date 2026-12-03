"""Orchestrator: runs one application through the fixed workflow, using the shared state store.

Each agent returns its own section; the orchestrator writes it to the CaseRecord with
``write_section`` (ownership enforced) and is the only code that sets ``status`` and
``escalation_reason``. Current steps: intake -> enrichment. Routing: an applicant with missing
fields is escalated to a person and the later steps are skipped. Errors propagate for now;
retry and escalation on errors come with failure handling (branch 10).
"""

from typing import Any

from underwriting_pipeline.agents.enrichment_agent import enrichment_agent
from underwriting_pipeline.agents.intake_agent import intake_agent
from underwriting_pipeline.case_record import CaseRecord, CaseStatus, CaseStore
from underwriting_pipeline.data_sources import DataSources
from underwriting_pipeline.llm_client import LLM, LLMClient
from underwriting_pipeline.model_fallback import FallbackLLM, fallback_model_name


def build_default_llm() -> FallbackLLM:
    """Real LLM for a run: per-agent models, falling back to UNDERWRITING_MODEL_FALLBACK.

    Raises LLMConfigError when the fallback model env var is missing (fail fast, before any case).
    """
    return FallbackLLM(LLMClient(), LLMClient(model=fallback_model_name()))


def run_case(
    raw_application: dict[str, Any],
    *,
    llm: LLM | None = None,
    sources: DataSources | None = None,
    store: CaseStore | None = None,
) -> CaseRecord:
    """Run one application through intake and enrichment, save the case and return it.

    ``llm=None`` uses ``build_default_llm()``; ``sources=None`` lets enrichment use its default
    sources; ``store=None`` saves to ``cases/``. The case ends COMPLETED, or NEEDS_HUMAN_REVIEW
    with ``escalation_reason`` when intake reports missing fields (enrichment is then skipped).
    """
    llm = llm if llm is not None else build_default_llm()
    store = store if store is not None else CaseStore()
    record = CaseRecord(
        case_id=raw_application["application_id"],
        raw_application=raw_application,
        status=CaseStatus.IN_PROGRESS,
    )

    applicant = intake_agent(raw_application, llm=llm)
    record.write_section("intake_agent", "applicant", applicant)
    if applicant.missing_fields:
        record.escalate("missing fields: " + ", ".join(applicant.missing_fields))
        store.save(record)
        return record

    enrichment = enrichment_agent(applicant, llm=llm, sources=sources)
    record.write_section("enrichment_agent", "enrichment", enrichment)

    record.status = CaseStatus.COMPLETED
    store.save(record)
    return record
