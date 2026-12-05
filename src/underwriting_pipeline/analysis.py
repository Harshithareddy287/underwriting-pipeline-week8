"""Cost and latency analysis over trace lines (DESIGN.md §9). Pure functions, no I/O.

A trace line is one parsed line of ``traces/<case_id>.jsonl`` (one line per step attempt).
Latency per case is the sum of its lines' ``duration_ms`` (the steps run one after another);
cost per case is the sum of ``cost_usd``. A case is NEEDS_HUMAN_REVIEW if any line is
``skipped`` or ``escalated``, otherwise COMPLETED (an ``error`` line followed by a successful
retry is a recovery). Retries are the ``error`` and ``escalated`` lines.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

REAL_TIME_TARGET_MS = 5000.0
MILLISECONDS_PER_HOUR = 3_600_000

TraceLine = dict[str, Any]


@dataclass(frozen=True)
class CaseSummary:
    """Totals for one case. ``cost_usd`` is None when any step's cost is unknown; ``retries``
    counts the failed attempts (error and escalated lines)."""

    case_id: str
    status: str
    decision: str | None
    total_ms: float
    tokens_in: int
    tokens_out: int
    cost_usd: float | None
    retries: int


@dataclass(frozen=True)
class StepSummary:
    """Averages for one step over the lines where it ran, and its share of total cost and time."""

    step: str
    average_ms: float
    average_tokens_in: float
    average_tokens_out: float
    average_cost_usd: float | None
    cost_share: float
    time_share: float


@dataclass(frozen=True)
class OverallSummary:
    """Case latency and cost across cases (cost figures use only cases with a known cost)."""

    case_count: int
    average_ms: float
    min_ms: float
    max_ms: float
    average_cost_usd: float | None
    min_cost_usd: float | None
    max_cost_usd: float | None


FAILED_ATTEMPT_STATUSES = {"error", "escalated"}


def _case_status(trace_lines: Sequence[TraceLine]) -> str:
    """NEEDS_HUMAN_REVIEW if any line is skipped or escalated, otherwise COMPLETED."""
    statuses = {line["status"] for line in trace_lines}
    if statuses & {"skipped", "escalated"}:
        return "NEEDS_HUMAN_REVIEW"
    return "COMPLETED"


def _decision(trace_lines: Sequence[TraceLine]) -> str | None:
    """The decision from the recommendation line, or None if there is none."""
    for line in trace_lines:
        if line["step"] == "recommendation" and line["status"] == "ok" and line["output"]:
            return line["output"]["decision"]
    return None


def summarize_case(trace_lines: Sequence[TraceLine]) -> CaseSummary:
    """Totals for one case's trace lines."""
    costs = [line["cost_usd"] for line in trace_lines]
    return CaseSummary(
        case_id=trace_lines[0]["case_id"],
        status=_case_status(trace_lines),
        decision=_decision(trace_lines),
        total_ms=sum(line["duration_ms"] for line in trace_lines),
        tokens_in=sum(line["tokens_in"] for line in trace_lines),
        tokens_out=sum(line["tokens_out"] for line in trace_lines),
        cost_usd=None if None in costs else sum(costs),
        retries=sum(line["status"] in FAILED_ATTEMPT_STATUSES for line in trace_lines),
    )


def _average(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _share(part: float, total: float) -> float:
    return part / total if total else 0.0


def summarize_steps(traces: Sequence[Sequence[TraceLine]]) -> list[StepSummary]:
    """Per-step averages (skipped lines left out) and shares, in the order steps first appear."""
    lines = [line for trace in traces for line in trace]
    total_ms = sum(line["duration_ms"] for line in lines)
    total_cost = sum(line["cost_usd"] or 0.0 for line in lines)
    steps = list(dict.fromkeys(line["step"] for line in lines))

    summaries = []
    for step in steps:
        step_lines = [line for line in lines if line["step"] == step]
        ran = [line for line in step_lines if line["status"] != "skipped"]
        known_costs = [line["cost_usd"] for line in ran if line["cost_usd"] is not None]
        summaries.append(
            StepSummary(
                step=step,
                average_ms=_average([line["duration_ms"] for line in ran]) or 0.0,
                average_tokens_in=_average([line["tokens_in"] for line in ran]) or 0.0,
                average_tokens_out=_average([line["tokens_out"] for line in ran]) or 0.0,
                average_cost_usd=_average(known_costs),
                cost_share=_share(sum(line["cost_usd"] or 0.0 for line in step_lines), total_cost),
                time_share=_share(sum(line["duration_ms"] for line in step_lines), total_ms),
            )
        )
    return summaries


def summarize_overall(case_summaries: Sequence[CaseSummary]) -> OverallSummary:
    """Average, min and max case latency and cost."""
    latencies = [summary.total_ms for summary in case_summaries]
    costs = [summary.cost_usd for summary in case_summaries if summary.cost_usd is not None]
    return OverallSummary(
        case_count=len(case_summaries),
        average_ms=_average(latencies) or 0.0,
        min_ms=min(latencies, default=0.0),
        max_ms=max(latencies, default=0.0),
        average_cost_usd=_average(costs),
        min_cost_usd=min(costs, default=None),
        max_cost_usd=max(costs, default=None),
    )


def cases_over_target(
    case_summaries: Sequence[CaseSummary], target_ms: float = REAL_TIME_TARGET_MS
) -> list[str]:
    """Ids of the cases whose latency is above ``target_ms`` (a case exactly on it is fine)."""
    return [summary.case_id for summary in case_summaries if summary.total_ms > target_ms]


def projected_cost_usd(average_cost_usd: float, applications: int) -> float:
    """Cost of ``applications`` cases at the average cost per case."""
    return average_cost_usd * applications


def applications_per_hour(average_ms: float) -> float:
    """Cases per hour when run one after another at the average latency."""
    return MILLISECONDS_PER_HOUR / average_ms
