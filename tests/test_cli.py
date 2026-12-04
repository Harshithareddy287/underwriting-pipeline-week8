"""Unit tests for the `underwriting` CLI (fake runner, tmp_path folders, no real API)."""

import json
from datetime import UTC, datetime

import pytest
import structlog

from underwriting_pipeline.case_record import CaseRecord, CaseStatus, CaseStore, Decision
from underwriting_pipeline.cli import (
    UnknownApplicationError,
    main,
    output_summary,
    select_applications,
    summary_row,
    trace_header,
    trace_rows,
)
from underwriting_pipeline.credit_bureau import MockCreditBureau
from underwriting_pipeline.tracing import TraceRecord, TraceWriter

APPLICATIONS = [
    {"application_id": "APP-001", "name": "jane DOE"},
    {"application_id": "APP-002", "name": "Kevin Brooks"},
    {"application_id": "APP-003", "name": "Robert Hale"},
]
TRACE_ID = "trace-1"
FAILURE_MESSAGE = "credit bureau down"
SIMULATED_FAIL_TIMES = {"TX-D1000004": 1000, "TX-D1000005": 1}

APPLICANT_OUTPUT = {"full_name": "Jane Doe", "missing_fields": []}
RISK_OUTPUT = {
    "credit_tier": "good",
    "risk_score": 0.2,
    "risk_factors": ["clean driving record"],
    "confidence": 0.9,
}
DECISION_OUTPUT = {"decision": "APPROVE", "rationale": "Clean, low-risk driver."}

# A full five-step trace: (step, agent, model, duration_ms, tokens_in, tokens_out, output).
FULL_TRACE_STEPS = [
    ("intake", "intake_agent", "claude-sonnet-5", 250.0, 100, 20, APPLICANT_OUTPUT),
    ("enrichment", "enrichment_agent", "claude-sonnet-5", 250.0, 100, 20, {"risk_flags": []}),
    ("credit_check", "credit_bureau", None, 250.0, 0, 0, "good"),
    ("risk_scoring", "risk_scoring_agent", "claude-opus-5-5-fast", 500.0, 100, 20, RISK_OUTPUT),
    ("recommendation", "recommendation_agent", "claude-opus-5-5-fast", 250.0, 100, 20,
     DECISION_OUTPUT),
]  # fmt: skip

OUTPUT_SUMMARIES = [
    ("intake_ok", {"step": "intake", "status": "ok", "output": APPLICANT_OUTPUT},
     "Jane Doe; missing fields: none"),
    ("intake_missing_fields", {"step": "intake", "status": "ok", "output": {
        "full_name": "Jane Doe", "missing_fields": ["date_of_birth", "vehicle_year"]}},
     "Jane Doe; missing fields: date_of_birth, vehicle_year"),
    ("enrichment_no_flags", {"step": "enrichment", "status": "ok", "output": {"risk_flags": []}},
     "risk flags: none"),
    ("enrichment_flags", {"step": "enrichment", "status": "ok",
                          "output": {"risk_flags": ["dui", "moving_violation"]}},
     "risk flags: dui, moving_violation"),
    ("credit_check_ok", {"step": "credit_check", "status": "ok", "output": "good"},
     "credit tier: good"),
    ("risk_scoring_ok", {"step": "risk_scoring", "status": "ok", "output": RISK_OUTPUT},
     "risk score 0.2, confidence 0.9"),
    ("recommendation_ok", {"step": "recommendation", "status": "ok", "output": DECISION_OUTPUT},
     "APPROVE: Clean, low-risk driver."),
    ("skipped", {"step": "enrichment", "status": "skipped", "output": None,
                 "error": "missing fields: date_of_birth"},
     "skipped: missing fields: date_of_birth"),
    ("error", {"step": "recommendation", "status": "error", "output": None,
               "error": "Reply is not valid JSON"},
     "error: Reply is not valid JSON"),
]  # fmt: skip


@pytest.fixture(autouse=True)
def _reset_structlog():
    """`underwriting run` calls configure_logging(), which changes global structlog state."""
    yield
    structlog.reset_defaults()


def _trace_record(case_id, step, agent, model, duration_ms, tokens_in, tokens_out, output):
    return TraceRecord(
        trace_id=TRACE_ID,
        case_id=case_id,
        step=step,
        agent=agent,
        model=model,
        input_source="case_record",
        input={"case_id": case_id},
        output=output,
        timestamp=datetime(2026, 12, 4, 9, 0, tzinfo=UTC),
        duration_ms=duration_ms,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        status="ok",
    )


def _full_trace_lines(case_id="APP-001") -> list[dict]:
    records = [_trace_record(case_id, *step) for step in FULL_TRACE_STEPS]
    return [json.loads(record.model_dump_json()) for record in records]


def _completed_record(case_id="APP-001") -> CaseRecord:
    return CaseRecord(
        case_id=case_id,
        trace_id=TRACE_ID,
        status=CaseStatus.COMPLETED,
        decision=Decision(**DECISION_OUTPUT),
    )


class _FakeRunner:
    """Stands in for run_case: records each case id and credit bureau, writes two trace lines
    and the case file; raises for the ids in ``fail_ids`` before writing anything."""

    def __init__(self, fail_ids=()) -> None:
        self.fail_ids = set(fail_ids)
        self.calls: list[str] = []
        self.credit_bureaus: list = []

    def __call__(self, raw_application, *, store, trace_writer, credit_bureau=None) -> CaseRecord:
        case_id = raw_application["application_id"]
        self.calls.append(case_id)
        self.credit_bureaus.append(credit_bureau)
        if case_id in self.fail_ids:
            raise RuntimeError(FAILURE_MESSAGE)
        trace_writer.write(_trace_record(case_id, *FULL_TRACE_STEPS[0]))
        trace_writer.write(_trace_record(case_id, *FULL_TRACE_STEPS[3]))
        record = _completed_record(case_id)
        store.save(record)
        return record


def _write_applications(tmp_path):
    path = tmp_path / "applications.json"
    path.write_text(json.dumps(APPLICATIONS), encoding="utf-8")
    return path


def _main(tmp_path, argv, runner=None) -> int:
    return main(
        argv,
        runner=runner if runner is not None else _FakeRunner(),
        applications_path=_write_applications(tmp_path),
        cases_directory=tmp_path / "cases",
        traces_directory=tmp_path / "traces",
    )


def _write_full_trace(tmp_path, case_id="APP-001"):
    writer = TraceWriter(tmp_path / "traces")
    for step in FULL_TRACE_STEPS:
        writer.write(_trace_record(case_id, *step))
    return writer.path_for(case_id)


def _write_old_files(tmp_path, case_id):
    (tmp_path / "traces").mkdir(exist_ok=True)
    (tmp_path / "cases").mkdir(exist_ok=True)
    (tmp_path / "traces" / f"{case_id}.jsonl").write_text('{"step": "old"}\n', encoding="utf-8")
    (tmp_path / "cases" / f"{case_id}.json").write_text("{}", encoding="utf-8")


def _split_lines(text) -> list[list[str]]:
    return [line.split() for line in text.splitlines()]


# ---------- select_applications ----------


def test_select_applications_ids_returns_them_in_given_order():
    selected = select_applications(APPLICATIONS, ["APP-003", "APP-001"])

    assert [application["application_id"] for application in selected] == ["APP-003", "APP-001"]


def test_select_applications_all_returns_every_application_in_file_order():
    selected = select_applications(APPLICATIONS, [], all_applications=True)

    assert selected == APPLICATIONS


def test_select_applications_unknown_id_raises_unknown_application_error():
    with pytest.raises(UnknownApplicationError):
        select_applications(APPLICATIONS, ["APP-001", "APP-999"])


# ---------- underwriting run: selection ----------


def test_main_run_ids_runs_only_those_cases(tmp_path):
    runner = _FakeRunner()

    _main(tmp_path, ["run", "APP-001", "APP-003"], runner)

    assert runner.calls == ["APP-001", "APP-003"]


def test_main_run_all_runs_every_case(tmp_path):
    runner = _FakeRunner()

    _main(tmp_path, ["run", "--all"], runner)

    assert runner.calls == ["APP-001", "APP-002", "APP-003"]


def test_main_run_all_succeed_exits_0(tmp_path):
    exit_code = _main(tmp_path, ["run", "--all"])

    assert exit_code == 0


def test_main_run_unknown_id_exits_2(tmp_path):
    exit_code = _main(tmp_path, ["run", "APP-001", "APP-999"])

    assert exit_code == 2


def test_main_run_unknown_id_runs_nothing(tmp_path):
    runner = _FakeRunner()

    _main(tmp_path, ["run", "APP-001", "APP-999"], runner)

    assert runner.calls == []


def test_main_run_unknown_id_names_it_in_error(tmp_path, capsys):
    _main(tmp_path, ["run", "APP-999"])

    assert "APP-999" in capsys.readouterr().err


# ---------- underwriting run: old files ----------


def test_main_run_replaces_old_trace_file_of_chosen_case(tmp_path):
    _write_old_files(tmp_path, "APP-001")

    _main(tmp_path, ["run", "APP-001"])

    lines = (tmp_path / "traces" / "APP-001.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["step"] for line in lines] == ["intake", "risk_scoring"]


def test_main_run_deletes_old_case_file_of_chosen_case(tmp_path):
    _write_old_files(tmp_path, "APP-002")

    _main(tmp_path, ["run", "APP-002"], _FakeRunner(fail_ids={"APP-002"}))

    assert not (tmp_path / "cases" / "APP-002.json").exists()


def test_main_run_keeps_files_of_cases_not_chosen(tmp_path):
    _write_old_files(tmp_path, "APP-003")

    _main(tmp_path, ["run", "APP-001"])

    assert (tmp_path / "traces" / "APP-003.jsonl").exists()


# ---------- underwriting run: a failing case ----------


def test_main_run_failing_case_other_cases_still_run(tmp_path):
    runner = _FakeRunner(fail_ids={"APP-002"})

    _main(tmp_path, ["run", "--all"], runner)

    assert runner.calls == ["APP-001", "APP-002", "APP-003"]


def test_main_run_failing_case_exits_1(tmp_path):
    exit_code = _main(tmp_path, ["run", "--all"], _FakeRunner(fail_ids={"APP-002"}))

    assert exit_code == 1


def test_main_run_failing_case_prints_case_and_error(tmp_path, capsys):
    _main(tmp_path, ["run", "--all"], _FakeRunner(fail_ids={"APP-002"}))

    assert f"APP-002 failed: {FAILURE_MESSAGE}" in capsys.readouterr().err


# ---------- underwriting run: summary ----------


def test_summary_row_completed_case_has_status_decision_and_totals():
    row = summary_row(_completed_record(), _full_trace_lines())

    assert row == ["APP-001", "COMPLETED", "APPROVE", "1500.0", "480"]


def test_summary_row_case_without_decision_shows_dash():
    record = CaseRecord(case_id="APP-001", status=CaseStatus.IN_PROGRESS)

    row = summary_row(record, _full_trace_lines())

    assert row[2] == "-"


def test_main_run_prints_summary_row_per_case(tmp_path, capsys):
    _main(tmp_path, ["run", "APP-001"])

    expected_row = ["APP-001", "COMPLETED", "APPROVE", "750.0", "240"]
    assert expected_row in _split_lines(capsys.readouterr().out)


# ---------- underwriting trace: table ----------


def test_trace_rows_step_row_has_every_column():
    rows = trace_rows(_full_trace_lines())

    assert rows[0] == ["1", "intake", "intake_agent", "claude-sonnet-5", "ok", "1", "250.0",
                       "100", "20", "120"]  # fmt: skip


def test_trace_rows_no_model_shows_dash():
    rows = trace_rows(_full_trace_lines())

    assert rows[2][3] == "-"


def test_trace_rows_attempt_column_shows_attempt_number():
    lines = _full_trace_lines()
    lines[2] = {**lines[2], "attempt": 2}

    rows = trace_rows(lines)

    assert rows[2][5] == "2"


def test_trace_rows_last_row_is_totals():
    rows = trace_rows(_full_trace_lines())

    assert rows[-1] == ["", "total", "", "", "", "", "1500.0", "400", "80", "480"]


def test_trace_rows_one_row_per_step_plus_totals():
    rows = trace_rows(_full_trace_lines())

    assert len(rows) == 6


# ---------- underwriting trace: header ----------


def test_trace_header_known_case_shows_status_and_decision():
    header = trace_header(_full_trace_lines(), _completed_record())

    assert header == "Case APP-001 | trace_id trace-1 | status COMPLETED | decision APPROVE"


def test_trace_header_unknown_case_shows_case_and_trace_id_only():
    header = trace_header(_full_trace_lines(), None)

    assert header == "Case APP-001 | trace_id trace-1"


# ---------- underwriting trace: outputs ----------


@pytest.mark.parametrize(
    "line, expected",
    [(line, expected) for _, line, expected in OUTPUT_SUMMARIES],
    ids=[name for name, _, _ in OUTPUT_SUMMARIES],
)
def test_output_summary_step_line_summarises_output_or_reason(line, expected):
    summary = output_summary(line)

    assert summary == expected


# ---------- underwriting trace: main ----------


def test_main_trace_existing_trace_exits_0(tmp_path):
    _write_full_trace(tmp_path)

    exit_code = _main(tmp_path, ["trace", "APP-001"])

    assert exit_code == 0


def test_main_trace_prints_totals_row(tmp_path, capsys):
    _write_full_trace(tmp_path)

    _main(tmp_path, ["trace", "APP-001"])

    assert ["total", "1500.0", "400", "80", "480"] in _split_lines(capsys.readouterr().out)


def test_main_trace_prints_header_with_saved_case_status(tmp_path, capsys):
    _write_full_trace(tmp_path)
    CaseStore(tmp_path / "cases").save(_completed_record())

    _main(tmp_path, ["trace", "APP-001"])

    expected = "Case APP-001 | trace_id trace-1 | status COMPLETED | decision APPROVE"
    assert expected in capsys.readouterr().out.splitlines()


def test_main_trace_prints_outputs_line_per_step(tmp_path, capsys):
    _write_full_trace(tmp_path)

    _main(tmp_path, ["trace", "APP-001"])

    assert "recommendation: APPROVE: Clean, low-risk driver." in capsys.readouterr().out


def test_main_trace_missing_trace_file_exits_1(tmp_path):
    exit_code = _main(tmp_path, ["trace", "APP-404"])

    assert exit_code == 1


def test_main_trace_missing_trace_file_names_the_file(tmp_path, capsys):
    _main(tmp_path, ["trace", "APP-404"])

    assert str(tmp_path / "traces" / "APP-404.jsonl") in capsys.readouterr().err


def test_main_trace_detail_prints_step_output_as_indented_json(tmp_path, capsys):
    _write_full_trace(tmp_path)

    _main(tmp_path, ["trace", "APP-001", "--detail"])

    assert json.dumps(RISK_OUTPUT, indent=2) in capsys.readouterr().out


def test_main_trace_without_detail_omits_indented_json(tmp_path, capsys):
    _write_full_trace(tmp_path)

    _main(tmp_path, ["trace", "APP-001"])

    assert json.dumps(RISK_OUTPUT, indent=2) not in capsys.readouterr().out


def test_main_trace_json_prints_raw_lines(tmp_path, capsys):
    trace_path = _write_full_trace(tmp_path)

    _main(tmp_path, ["trace", "APP-001", "--json"])

    assert capsys.readouterr().out.splitlines() == trace_path.read_text().splitlines()


# ---------- underwriting analyze ----------

# Two priced steps per case: 2,500 ms, 300 in / 70 out, $0.0004 + $0.0036 = $0.004, APPROVE.
PRICED_STEPS = [
    (("intake", "intake_agent", "claude-sonnet-5", 1000.0, 100, 20, APPLICANT_OUTPUT), 0.0004),
    (("recommendation", "recommendation_agent", "claude-opus-5-5-fast", 1500.0, 200, 50,
      DECISION_OUTPUT), 0.0036),
]  # fmt: skip


def _write_priced_trace(tmp_path, case_id):
    writer = TraceWriter(tmp_path / "traces")
    for step, cost in PRICED_STEPS:
        writer.write(_trace_record(case_id, *step).model_copy(update={"cost_usd": cost}))


def _analysis_row(case_id, retries="0") -> list[str]:
    return [case_id, "COMPLETED", "APPROVE", "2500.0", "300", "70", "0.004000", retries]


def test_main_analyze_ids_exits_0(tmp_path):
    _write_priced_trace(tmp_path, "APP-001")

    exit_code = _main(tmp_path, ["analyze", "APP-001"])

    assert exit_code == 0


def test_main_analyze_ids_prints_a_row_per_case(tmp_path, capsys):
    _write_priced_trace(tmp_path, "APP-001")
    _write_priced_trace(tmp_path, "APP-002")

    _main(tmp_path, ["analyze", "APP-001", "APP-002"])

    rows = _split_lines(capsys.readouterr().out)
    assert [_analysis_row("APP-001") in rows, _analysis_row("APP-002") in rows] == [True, True]


def test_main_analyze_ids_leaves_out_cases_not_named(tmp_path, capsys):
    _write_priced_trace(tmp_path, "APP-001")
    _write_priced_trace(tmp_path, "APP-002")

    _main(tmp_path, ["analyze", "APP-001"])

    assert _analysis_row("APP-002") not in _split_lines(capsys.readouterr().out)


def test_main_analyze_all_includes_every_trace_in_folder(tmp_path, capsys):
    _write_priced_trace(tmp_path, "APP-001")
    _write_priced_trace(tmp_path, "APP-003")

    _main(tmp_path, ["analyze", "--all"])

    rows = _split_lines(capsys.readouterr().out)
    assert [_analysis_row("APP-001") in rows, _analysis_row("APP-003") in rows] == [True, True]


def test_main_analyze_missing_trace_exits_1(tmp_path):
    _write_priced_trace(tmp_path, "APP-001")

    exit_code = _main(tmp_path, ["analyze", "APP-001", "APP-404"])

    assert exit_code == 1


def test_main_analyze_missing_trace_names_the_file(tmp_path, capsys):
    _main(tmp_path, ["analyze", "APP-404"])

    assert str(tmp_path / "traces" / "APP-404.jsonl") in capsys.readouterr().err


def test_main_analyze_all_with_no_traces_exits_1(tmp_path):
    exit_code = _main(tmp_path, ["analyze", "--all"])

    assert exit_code == 1


def test_main_analyze_shows_retries_per_case(tmp_path, capsys):
    # A failed first attempt of the intake step, then the priced steps: 1 retry.
    writer = TraceWriter(tmp_path / "traces")
    failed = _trace_record("APP-005", "intake", "intake_agent", None, 0.0, 0, 0, None)
    writer.write(failed.model_copy(update={"status": "error", "cost_usd": 0.0}))
    _write_priced_trace(tmp_path, "APP-005")

    _main(tmp_path, ["analyze", "APP-005"])

    assert _analysis_row("APP-005", retries="1") in _split_lines(capsys.readouterr().out)


# ---------- underwriting run --simulate-failures ----------


def _simulated_bureau(tmp_path):
    runner = _FakeRunner()
    _main(tmp_path, ["run", "APP-001", "--simulate-failures"], runner)
    return runner.credit_bureaus[0]


def test_main_run_without_simulate_failures_uses_default_credit_bureau(tmp_path):
    runner = _FakeRunner()

    _main(tmp_path, ["run", "APP-001"], runner)

    assert runner.credit_bureaus == [None]


def test_main_run_simulate_failures_passes_mock_bureau_with_fail_times(tmp_path):
    credit_bureau = _simulated_bureau(tmp_path)

    assert (type(credit_bureau), credit_bureau.fail_times) == (
        MockCreditBureau,
        SIMULATED_FAIL_TIMES,
    )
