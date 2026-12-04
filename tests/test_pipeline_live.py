"""Live test: the whole pipeline with the real models. Run locally with `pytest -m live -v -rs`.

APP-001 (clean, experienced driver) runs end to end once: four agents, real Foundry calls, the
mock sources and credit bureau, case and trace files in tmp folders.
"""

import pytest

from underwriting_pipeline.case_record import CaseStatus, CaseStore
from underwriting_pipeline.orchestrator import run_case
from underwriting_pipeline.tracing import TraceWriter

pytestmark = pytest.mark.live

REQUIRED_ENV_VARS = [
    "ANTHROPIC_FOUNDRY_API_KEY",
    "ANTHROPIC_FOUNDRY_BASE_URL",
    "UNDERWRITING_MODEL_INTAKE",
    "UNDERWRITING_MODEL_ENRICHMENT",
    "UNDERWRITING_MODEL_RISK_SCORING",
    "UNDERWRITING_MODEL_RECOMMENDATION",
    "UNDERWRITING_MODEL_FALLBACK",
]


def test_real_pipeline_clean_applicant_completes_with_approve(
    skip_without_env, applications_by_id, tmp_path
):
    skip_without_env(REQUIRED_ENV_VARS)
    trace_writer = TraceWriter(tmp_path / "traces")

    record = run_case(
        applications_by_id["APP-001"],
        store=CaseStore(tmp_path / "cases"),
        trace_writer=trace_writer,
    )

    trace_line_count = len(trace_writer.path_for("APP-001").read_text().splitlines())
    assert (record.status, record.decision.decision, trace_line_count) == (
        CaseStatus.COMPLETED,
        "APPROVE",
        5,
    )
