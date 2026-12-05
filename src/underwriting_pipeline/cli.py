"""The `underwriting` command line (DESIGN.md §6).

- ``underwriting run APP-001 APP-002`` or ``underwriting run --all``: runs applications from
  ``data/applications.json`` through the pipeline and prints a summary table. With
  ``--simulate-failures`` the credit bureau always times out for APP-004 and times out once for
  APP-005 (the failure-handling demo, DESIGN.md §7).
- ``underwriting trace APP-001``: prints a case's trace as a readable table (one row per step
  attempt), with ``--detail``
  (full input and output per step) or ``--json`` (the raw lines).
- ``underwriting analyze APP-001 APP-002`` or ``underwriting analyze --all``: cost and latency
  across cases, with retries per case (DESIGN.md §9).

The logic lives in small functions (selection, rows, summaries) so it can be tested without a
terminal; ``main`` only parses the arguments and calls them. Paths are relative to the current
folder (the repo root).
"""

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from underwriting_pipeline.analysis import (
    REAL_TIME_TARGET_MS,
    applications_per_hour,
    cases_over_target,
    projected_cost_usd,
    summarize_case,
    summarize_overall,
    summarize_steps,
)
from underwriting_pipeline.case_record import CaseRecord, CaseStore
from underwriting_pipeline.credit_bureau import MockCreditBureau
from underwriting_pipeline.logging_config import configure_logging
from underwriting_pipeline.orchestrator import run_case
from underwriting_pipeline.tracing import TraceWriter

DEFAULT_APPLICATIONS_PATH = Path("data/applications.json")
DEFAULT_CASES_DIRECTORY = Path("cases")
DEFAULT_TRACES_DIRECTORY = Path("traces")

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE_ERROR = 2

# --simulate-failures: credit bureau timeouts per license number (APP-004 always, APP-005 once).
SIMULATED_FAIL_TIMES = {"TX-D1000004": 1000, "TX-D1000005": 1}

SUMMARY_HEADERS = ["case", "status", "decision", "total_ms", "tokens"]
TRACE_HEADERS = ["#", "step", "agent", "model", "status", "attempt", "ms", "in", "out", "used"]
CASE_ANALYSIS_HEADERS = [
    "case", "status", "decision", "total_ms", "tokens_in", "tokens_out", "cost_usd", "retries",
]  # fmt: skip
STEP_ANALYSIS_HEADERS = [
    "step", "avg_ms", "avg_in", "avg_out", "avg_cost_usd", "cost_%", "time_%",
]  # fmt: skip
PROJECTION_SIZES = (1_000, 100_000)

Runner = Callable[..., CaseRecord]


class UnknownApplicationError(ValueError):
    """An application id that is not in the applications file."""


# ---------- run ----------


def load_applications(path: Path) -> list[dict[str, Any]]:
    """Read the applications file (a JSON list of raw applications)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def select_applications(
    applications: list[dict[str, Any]], case_ids: Sequence[str], all_applications: bool = False
) -> list[dict[str, Any]]:
    """The applications to run: all of them in file order, or ``case_ids`` in the given order.

    Raises UnknownApplicationError naming every id that is not in ``applications``.
    """
    if all_applications:
        return list(applications)
    by_id = {application["application_id"]: application for application in applications}
    unknown = [case_id for case_id in case_ids if case_id not in by_id]
    if unknown:
        raise UnknownApplicationError(
            f"Unknown application id: {', '.join(unknown)} (known: {', '.join(by_id)})"
        )
    return [by_id[case_id] for case_id in case_ids]


def clear_case_files(
    case_ids: Sequence[str], cases_directory: Path, traces_directory: Path
) -> None:
    """Delete the old case file and trace file of each case, so a run starts clean."""
    for case_id in case_ids:
        CaseStore(cases_directory).path_for(case_id).unlink(missing_ok=True)
        TraceWriter(traces_directory).path_for(case_id).unlink(missing_ok=True)


def summary_row(record: CaseRecord, trace_lines: list[dict[str, Any]]) -> list[str]:
    """Summary columns for one case: case, status, decision ("-" if none), total ms, tokens."""
    total_ms = sum(line["duration_ms"] for line in trace_lines)
    total_tokens = sum(line["tokens_used"] for line in trace_lines)
    decision = record.decision.decision if record.decision is not None else "-"
    return [record.case_id, record.status.value, decision, f"{total_ms:.1f}", str(total_tokens)]


def run_command(
    case_ids: Sequence[str],
    *,
    all_applications: bool,
    runner: Runner,
    applications_path: Path,
    cases_directory: Path,
    traces_directory: Path,
    simulate_failures: bool = False,
) -> int:
    """Run the chosen applications, print a summary, and return the exit code.

    ``simulate_failures`` gives the runner ``MockCreditBureau(fail_times=SIMULATED_FAIL_TIMES)``;
    otherwise ``credit_bureau=None`` (the runner's default). An unknown id (or no ids and no
    --all) runs nothing and returns 2. A case that raises is reported on stderr and the others
    still run; the exit code is then 1.
    """
    if not case_ids and not all_applications:
        print("Give application ids or --all.", file=sys.stderr)
        return EXIT_USAGE_ERROR
    try:
        selected = select_applications(
            load_applications(applications_path), case_ids, all_applications
        )
    except UnknownApplicationError as error:
        print(error, file=sys.stderr)
        return EXIT_USAGE_ERROR

    selected_ids = [application["application_id"] for application in selected]
    clear_case_files(selected_ids, cases_directory, traces_directory)
    configure_logging()
    store = CaseStore(cases_directory)
    trace_writer = TraceWriter(traces_directory)
    credit_bureau = MockCreditBureau(fail_times=SIMULATED_FAIL_TIMES) if simulate_failures else None

    rows: list[list[str]] = []
    exit_code = EXIT_OK
    for application in selected:
        case_id = application["application_id"]
        try:
            record = runner(
                application, store=store, trace_writer=trace_writer, credit_bureau=credit_bureau
            )
        except Exception as error:
            print(f"{case_id} failed: {error}", file=sys.stderr)
            exit_code = EXIT_FAILED
            continue
        rows.append(summary_row(record, read_trace(traces_directory, case_id)))

    print(format_table(SUMMARY_HEADERS, rows))
    return exit_code


# ---------- trace ----------


def read_trace(traces_directory: Path, case_id: str) -> list[dict[str, Any]]:
    """The case's trace lines, parsed. Raises FileNotFoundError if there is no trace file."""
    text = TraceWriter(traces_directory).path_for(case_id).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def load_case(cases_directory: Path, case_id: str) -> CaseRecord | None:
    """The saved case record, or None if the case was never saved."""
    store = CaseStore(cases_directory)
    if not store.path_for(case_id).exists():
        return None
    return store.load(case_id)


def trace_header(trace_lines: list[dict[str, Any]], record: CaseRecord | None) -> str:
    """One line: case and trace_id, plus the final status and decision when the case is known."""
    first_line = trace_lines[0]
    parts = [f"Case {first_line['case_id']}", f"trace_id {first_line['trace_id']}"]
    if record is not None:
        parts.append(f"status {record.status.value}")
        if record.decision is not None:
            parts.append(f"decision {record.decision.decision}")
    return " | ".join(parts)


def trace_rows(trace_lines: list[dict[str, Any]]) -> list[list[str]]:
    """One row per step attempt (model "-" when no LLM was used), then a totals row."""
    rows = [
        [
            str(index),
            line["step"],
            line["agent"],
            line["model"] or "-",
            line["status"],
            str(line["attempt"]),
            f"{line['duration_ms']:.1f}",
            str(line["tokens_in"]),
            str(line["tokens_out"]),
            str(line["tokens_used"]),
        ]
        for index, line in enumerate(trace_lines, start=1)
    ]
    totals = [
        "",
        "total",
        "",
        "",
        "",
        "",
        f"{sum(line['duration_ms'] for line in trace_lines):.1f}",
        str(sum(line["tokens_in"] for line in trace_lines)),
        str(sum(line["tokens_out"] for line in trace_lines)),
        str(sum(line["tokens_used"] for line in trace_lines)),
    ]
    return [*rows, totals]


def output_summary(line: dict[str, Any]) -> str:
    """A short summary of one step's output, or its skip/error reason."""
    if line["status"] != "ok":
        return f"{line['status']}: {line.get('error')}"
    output = line["output"]
    match line["step"]:
        case "intake":
            missing_fields = ", ".join(output.get("missing_fields") or []) or "none"
            return f"{output.get('full_name') or '-'}; missing fields: {missing_fields}"
        case "enrichment":
            return f"risk flags: {', '.join(output.get('risk_flags') or []) or 'none'}"
        case "credit_check":
            return f"credit tier: {output}"
        case "risk_scoring":
            return f"risk score {output['risk_score']}, confidence {output['confidence']}"
        case "recommendation":
            return f"{output['decision']}: {output['rationale']}"
        case _:
            return json.dumps(output)


def trace_command(
    case_id: str,
    *,
    detail: bool,
    as_json: bool,
    cases_directory: Path,
    traces_directory: Path,
) -> int:
    """Print a case's trace (table, outputs, optional detail) or raw lines; return exit code."""
    trace_path = TraceWriter(traces_directory).path_for(case_id)
    if not trace_path.exists():
        print(
            f"No trace for {case_id}: {trace_path} does not exist "
            f"(run `underwriting run {case_id}` first).",
            file=sys.stderr,
        )
        return EXIT_FAILED

    if as_json:
        print(trace_path.read_text(encoding="utf-8"), end="")
        return EXIT_OK

    trace_lines = read_trace(traces_directory, case_id)
    print(trace_header(trace_lines, load_case(cases_directory, case_id)))
    print()
    print(format_table(TRACE_HEADERS, trace_rows(trace_lines)))
    print()
    print("Outputs")
    for line in trace_lines:
        print(f"  {line['step']}: {output_summary(line)}")
    if detail:
        for index, line in enumerate(trace_lines, start=1):
            print()
            print(f"[{index}] {line['step']} input ({line['input_source']}):")
            print(json.dumps(line["input"], indent=2))
            print(f"[{index}] {line['step']} output:")
            print(json.dumps(line["output"], indent=2))
    return EXIT_OK


# ---------- analyze ----------


def _usd(value: float | None) -> str:
    """A cost to 6 decimals, or "-" when it is unknown."""
    return f"{value:.6f}" if value is not None else "-"


def analysis_report(traces: list[list[dict[str, Any]]]) -> str:
    """The cost and latency report for the given traces (one list of lines per case)."""
    cases = [summarize_case(trace_lines) for trace_lines in traces]
    steps = summarize_steps(traces)
    overall = summarize_overall(cases)

    case_rows = [
        [
            case.case_id,
            case.status,
            case.decision or "-",
            f"{case.total_ms:.1f}",
            str(case.tokens_in),
            str(case.tokens_out),
            _usd(case.cost_usd),
            str(case.retries),
        ]
        for case in cases
    ]
    step_rows = [
        [
            step.step,
            f"{step.average_ms:.1f}",
            f"{step.average_tokens_in:.0f}",
            f"{step.average_tokens_out:.0f}",
            _usd(step.average_cost_usd),
            f"{step.cost_share * 100:.1f}",
            f"{step.time_share * 100:.1f}",
        ]
        for step in steps
    ]
    over_target = cases_over_target(cases)
    lines = [
        "Per case",
        format_table(CASE_ANALYSIS_HEADERS, case_rows),
        "",
        "Per step (averages over the steps that ran; share of total cost and time)",
        format_table(STEP_ANALYSIS_HEADERS, step_rows),
        "",
        f"Overall ({overall.case_count} cases)",
        f"  latency ms: average {overall.average_ms:.1f}, min {overall.min_ms:.1f}, "
        f"max {overall.max_ms:.1f}",
        f"  cost USD:   average {_usd(overall.average_cost_usd)}, "
        f"min {_usd(overall.min_cost_usd)}, max {_usd(overall.max_cost_usd)}",
        "",
        f"Real-time target {REAL_TIME_TARGET_MS:.0f} ms: "
        + (f"over target: {', '.join(over_target)}" if over_target else "all cases within it"),
    ]
    if overall.average_cost_usd is not None:
        lines.append("")
        lines += [
            f"Projected cost for {size:,} applications: "
            f"${projected_cost_usd(overall.average_cost_usd, size):,.2f}"
            for size in PROJECTION_SIZES
        ]
    if overall.average_ms > 0:
        lines.append(
            f"Sequential throughput: {applications_per_hour(overall.average_ms):,.0f} "
            f"applications per hour (at {overall.average_ms:.1f} ms per case)"
        )
    return "\n".join(lines)


def analyze_command(case_ids: Sequence[str], *, all_traces: bool, traces_directory: Path) -> int:
    """Print the cost and latency report for the chosen cases; return the exit code.

    ``all_traces`` means every ``*.jsonl`` file in ``traces_directory``. Any missing trace (or no
    traces at all) prints a message and returns 1; no ids and no --all returns 2.
    """
    if not case_ids and not all_traces:
        print("Give application ids or --all.", file=sys.stderr)
        return EXIT_USAGE_ERROR
    if all_traces:
        case_ids = [path.stem for path in sorted(Path(traces_directory).glob("*.jsonl"))]
        if not case_ids:
            print(f"No traces in {traces_directory} (run `underwriting run`).", file=sys.stderr)
            return EXIT_FAILED

    trace_paths = [TraceWriter(traces_directory).path_for(case_id) for case_id in case_ids]
    missing = [path for path in trace_paths if not path.exists()]
    if missing:
        for path in missing:
            print(f"No trace: {path} does not exist.", file=sys.stderr)
        return EXIT_FAILED

    print(analysis_report([read_trace(traces_directory, case_id) for case_id in case_ids]))
    return EXIT_OK


# ---------- shared ----------


def format_table(headers: list[str], rows: list[list[str]]) -> str:
    """Rows as left-aligned columns separated by two spaces, under a header and a rule."""
    widths = [max(len(cell) for cell in column) for column in zip(headers, *rows, strict=True)]
    lines = [headers, ["-" * width for width in widths], *rows]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(line, widths, strict=True)).rstrip()
        for line in lines
    )


def build_parser() -> argparse.ArgumentParser:
    """The argument parser for `underwriting` and its subcommands."""
    parser = argparse.ArgumentParser(
        prog="underwriting",
        description="Personal auto underwriting pipeline (mock data): run cases and read traces.",
    )
    subcommands = parser.add_subparsers(dest="command", required=True, metavar="command")

    run_parser = subcommands.add_parser(
        "run",
        help="run applications through the pipeline",
        description="Run applications from data/applications.json through the four agents. "
        "Old cases/<id>.json and traces/<id>.jsonl of the chosen cases are deleted first.",
    )
    run_parser.add_argument(
        "case_ids", nargs="*", metavar="APPLICATION_ID", help="application ids, e.g. APP-001"
    )
    run_parser.add_argument("--all", action="store_true", help="run every application in the file")
    run_parser.add_argument(
        "--simulate-failures",
        action="store_true",
        help="demo failure handling: the credit bureau always times out for APP-004 "
        "(escalated, REFER) and times out once for APP-005 (retried, recovers)",
    )

    trace_parser = subcommands.add_parser(
        "trace",
        help="show a case's trace",
        description="Show traces/<id>.jsonl as a table with totals and a summary of each "
        "step's output.",
    )
    trace_parser.add_argument("case_id", metavar="APPLICATION_ID", help="e.g. APP-001")
    output_format = trace_parser.add_mutually_exclusive_group()
    output_format.add_argument(
        "--detail", action="store_true", help="also print each step's full input and output"
    )
    output_format.add_argument(
        "--json", action="store_true", help="print the raw trace lines (JSON Lines) only"
    )

    analyze_parser = subcommands.add_parser(
        "analyze",
        help="cost and latency across cases",
        description="Cost and latency from traces/<id>.jsonl: per case, per step, overall, the "
        "cases over the 5 s real-time target, projected cost and sequential throughput.",
    )
    analyze_parser.add_argument(
        "case_ids", nargs="*", metavar="APPLICATION_ID", help="application ids, e.g. APP-001"
    )
    analyze_parser.add_argument(
        "--all", action="store_true", help="analyze every trace in the traces folder"
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    runner: Runner = run_case,
    applications_path: Path = DEFAULT_APPLICATIONS_PATH,
    cases_directory: Path = DEFAULT_CASES_DIRECTORY,
    traces_directory: Path = DEFAULT_TRACES_DIRECTORY,
) -> int:
    """Entry point of `underwriting`: parse the arguments and run the subcommand."""
    arguments = build_parser().parse_args(argv)
    if arguments.command == "run":
        return run_command(
            arguments.case_ids,
            all_applications=arguments.all,
            runner=runner,
            applications_path=applications_path,
            cases_directory=cases_directory,
            traces_directory=traces_directory,
            simulate_failures=arguments.simulate_failures,
        )
    if arguments.command == "analyze":
        return analyze_command(
            arguments.case_ids, all_traces=arguments.all, traces_directory=traces_directory
        )
    return trace_command(
        arguments.case_id,
        detail=arguments.detail,
        as_json=arguments.json,
        cases_directory=cases_directory,
        traces_directory=traces_directory,
    )
