"""Unit tests for analysis: cost and latency over trace lines (small hand-checked numbers)."""

import dataclasses

import pytest

from underwriting_pipeline.analysis import (
    REAL_TIME_TARGET_MS,
    applications_per_hour,
    cases_over_target,
    projected_cost_usd,
    summarize_case,
    summarize_overall,
    summarize_steps,
)


def _line(case_id, step, duration_ms, tokens_in, tokens_out, cost, status="ok", output=None):
    return {
        "case_id": case_id,
        "step": step,
        "status": status,
        "duration_ms": duration_ms,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "tokens_used": tokens_in + tokens_out,
        "cost_usd": cost,
        "output": output,
        "error": None,
    }


def _decision(value):
    return {"decision": value, "rationale": "test"}


# APP-001: 4,000 ms, 400 in / 110 out, $0.0064, APPROVE.
#   intake 100 x $2 + 20 x $10 = $0.0004; risk 200 x $8 + 40 x $40 = $0.0032;
#   recommendation 100 x $8 + 50 x $40 = $0.0028 (all per 1M tokens).
CASE_A = [
    _line("APP-001", "intake", 1000.0, 100, 20, 0.0004),
    _line("APP-001", "risk_scoring", 2000.0, 200, 40, 0.0032),
    _line("APP-001", "recommendation", 1000.0, 100, 50, 0.0028, output=_decision("APPROVE")),
]
# APP-002: 6,000 ms, 500 in / 110 out, $0.0072, REFER (recommendation 200 x $8 + 50 x $40).
CASE_B = [
    _line("APP-002", "intake", 1500.0, 100, 20, 0.0004),
    _line("APP-002", "risk_scoring", 3000.0, 200, 40, 0.0032),
    _line("APP-002", "recommendation", 1500.0, 200, 50, 0.0036, output=_decision("REFER")),
]
# APP-006: missing fields; risk scoring skipped (0 ms, no tokens); REFER without the LLM.
CASE_SKIPPED = [
    _line("APP-006", "intake", 1000.0, 100, 20, 0.0004),
    _line("APP-006", "risk_scoring", 0.0, 0, 0, 0.0, status="skipped"),
    _line("APP-006", "recommendation", 1.0, 0, 0, 0.0, output=_decision("REFER")),
]
# APP-004: no recommendation line (a partial trace).
CASE_NO_RECOMMENDATION = [
    _line("APP-004", "intake", 1000.0, 100, 20, 0.0004),
]
# APP-005: the credit check timed out once, then the retry worked (a recovery).
CASE_RECOVERED = [
    _line("APP-005", "intake", 1000.0, 100, 20, 0.0004),
    _line("APP-005", "credit_check", 3000.0, 0, 0, 0.0, status="error"),
    _line("APP-005", "credit_check", 1.0, 0, 0, 0.0),
    _line("APP-005", "risk_scoring", 2000.0, 200, 40, 0.0032),
    _line("APP-005", "recommendation", 1000.0, 100, 50, 0.0028, output=_decision("APPROVE")),
]
# APP-004 with --simulate-failures: the credit check failed on every attempt and was escalated.
CASE_ESCALATED = [
    _line("APP-004", "intake", 1000.0, 100, 20, 0.0004),
    _line("APP-004", "credit_check", 3000.0, 0, 0, 0.0, status="error"),
    _line("APP-004", "credit_check", 3000.0, 0, 0, 0.0, status="error"),
    _line("APP-004", "credit_check", 3000.0, 0, 0, 0.0, status="escalated"),
    _line("APP-004", "risk_scoring", 0.0, 0, 0, 0.0, status="skipped"),
    _line("APP-004", "recommendation", 1.0, 0, 0, 0.0, output=_decision("REFER")),
]
# APP-009: one line with an unknown model (cost None).
CASE_UNKNOWN_COST = [
    _line("APP-009", "intake", 1000.0, 100, 20, None),
    _line("APP-009", "recommendation", 1000.0, 100, 50, 0.0028, output=_decision("APPROVE")),
]

CASE_A_FIELDS = [
    ("case_id", "APP-001"),
    ("status", "COMPLETED"),
    ("decision", "APPROVE"),
    ("total_ms", pytest.approx(4000.0)),
    ("tokens_in", 400),
    ("tokens_out", 110),
    ("cost_usd", pytest.approx(0.0064)),
    ("retries", 0),
]


def _step(summaries, step):
    return next(summary for summary in summaries if summary.step == step)


def _summaries(*traces):
    return [summarize_case(trace) for trace in traces]


# ---------- summarize_case ----------


@pytest.mark.parametrize("field, expected", CASE_A_FIELDS, ids=[f for f, _ in CASE_A_FIELDS])
def test_summarize_case_completed_case_field(field, expected):
    summary = summarize_case(CASE_A)

    assert getattr(summary, field) == expected


def test_summarize_case_skipped_steps_status_needs_human_review():
    summary = summarize_case(CASE_SKIPPED)

    assert summary.status == "NEEDS_HUMAN_REVIEW"


def test_summarize_case_error_then_successful_retry_status_completed():
    summary = summarize_case(CASE_RECOVERED)

    assert summary.status == "COMPLETED"


def test_summarize_case_escalated_line_status_needs_human_review():
    summary = summarize_case(CASE_ESCALATED)

    assert summary.status == "NEEDS_HUMAN_REVIEW"


@pytest.mark.parametrize(
    "trace, expected",
    [(CASE_A, 0), (CASE_RECOVERED, 1), (CASE_ESCALATED, 3)],
    ids=["no_retries", "recovered_after_one", "escalated_after_three"],
)
def test_summarize_case_retries_counts_error_and_escalated_lines(trace, expected):
    summary = summarize_case(trace)

    assert summary.retries == expected


def test_summarize_case_no_recommendation_line_decision_none():
    summary = summarize_case(CASE_NO_RECOMMENDATION)

    assert summary.decision is None


def test_summarize_case_unknown_line_cost_case_cost_none():
    summary = summarize_case(CASE_UNKNOWN_COST)

    assert summary.cost_usd is None


# ---------- summarize_steps ----------


def test_summarize_steps_keeps_pipeline_order():
    steps = summarize_steps([CASE_A, CASE_B])

    assert [summary.step for summary in steps] == ["intake", "risk_scoring", "recommendation"]


def test_summarize_steps_average_ms_per_step():
    steps = summarize_steps([CASE_A, CASE_B])

    assert [summary.average_ms for summary in steps] == pytest.approx([1250.0, 2500.0, 1250.0])


def test_summarize_steps_average_tokens_per_step():
    steps = summarize_steps([CASE_A, CASE_B])

    recommendation = _step(steps, "recommendation")
    tokens = (recommendation.average_tokens_in, recommendation.average_tokens_out)
    assert tokens == pytest.approx((150.0, 50.0))


def test_summarize_steps_average_cost_per_step():
    steps = summarize_steps([CASE_A, CASE_B])

    assert _step(steps, "recommendation").average_cost_usd == pytest.approx(0.0032)


def test_summarize_steps_cost_share_is_step_cost_over_total_cost():
    # risk scoring: $0.0064 of $0.0136 in total
    steps = summarize_steps([CASE_A, CASE_B])

    assert _step(steps, "risk_scoring").cost_share == pytest.approx(0.0064 / 0.0136)


def test_summarize_steps_time_share_is_step_time_over_total_time():
    # risk scoring: 5,000 ms of 10,000 ms in total
    steps = summarize_steps([CASE_A, CASE_B])

    assert _step(steps, "risk_scoring").time_share == pytest.approx(0.5)


def test_summarize_steps_shares_add_up_to_one():
    steps = summarize_steps([CASE_A, CASE_B])

    assert sum(summary.cost_share for summary in steps) == pytest.approx(1.0)


def test_summarize_steps_skipped_lines_not_in_averages():
    # APP-006's skipped risk line (0 ms) must not pull the 2,500 ms average down.
    steps = summarize_steps([CASE_A, CASE_B, CASE_SKIPPED])

    assert _step(steps, "risk_scoring").average_ms == pytest.approx(2500.0)


# ---------- summarize_overall ----------


def test_summarize_overall_latency_and_cost_average_min_max():
    overall = summarize_overall(_summaries(CASE_A, CASE_B))

    assert dataclasses.astuple(overall) == pytest.approx(
        (2, 5000.0, 4000.0, 6000.0, 0.0068, 0.0064, 0.0072)
    )


def test_summarize_overall_unknown_cost_case_left_out_of_cost_figures():
    overall = summarize_overall(_summaries(CASE_A, CASE_UNKNOWN_COST))

    assert overall.average_cost_usd == pytest.approx(0.0064)


# ---------- real-time target ----------


def test_real_time_target_is_5000_ms():
    assert REAL_TIME_TARGET_MS == 5000.0


def test_cases_over_target_lists_only_cases_above_it():
    exactly_on_target = [_line("APP-003", "intake", 5000.0, 0, 0, 0.0)]

    over = cases_over_target(_summaries(CASE_A, CASE_B, exactly_on_target))

    assert over == ["APP-002"]


# ---------- projections and throughput ----------


@pytest.mark.parametrize(
    "applications, expected",
    [(1_000, 6.8), (100_000, 680.0)],
    ids=["per_1000", "per_100000"],
)
def test_projected_cost_usd_is_average_case_cost_times_applications(applications, expected):
    projected = projected_cost_usd(0.0068, applications)

    assert projected == pytest.approx(expected)


def test_applications_per_hour_sequential_at_average_latency():
    # 3,600,000 ms per hour / 5,000 ms per application
    throughput = applications_per_hour(5000.0)

    assert throughput == pytest.approx(720.0)
