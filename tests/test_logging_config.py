"""Unit tests for configure_logging (structlog): JSON lines in CI or with LOG_FORMAT=json."""

import json

import pytest
import structlog

from underwriting_pipeline.logging_config import configure_logging


@pytest.fixture(autouse=True)
def _reset_structlog():
    """configure_logging changes global structlog state: undo it after each test."""
    yield
    structlog.reset_defaults()


def _log_one_event(capsys) -> str:
    """Log one event after configure_logging() and return the last line written."""
    capsys.readouterr()
    structlog.get_logger().info("case_completed", case_id="APP-001")
    captured = capsys.readouterr()
    return (captured.out + captured.err).strip().splitlines()[-1]


def test_configure_logging_log_format_json_outputs_json_with_event(monkeypatch, capsys):
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.setenv("LOG_FORMAT", "json")
    configure_logging()

    line = _log_one_event(capsys)

    assert json.loads(line)["event"] == "case_completed"


def test_configure_logging_ci_true_outputs_json_with_event(monkeypatch, capsys):
    monkeypatch.delenv("LOG_FORMAT", raising=False)
    monkeypatch.setenv("CI", "true")
    configure_logging()

    line = _log_one_event(capsys)

    assert json.loads(line)["event"] == "case_completed"


def test_configure_logging_no_flags_outputs_console_not_json(monkeypatch, capsys):
    monkeypatch.delenv("LOG_FORMAT", raising=False)
    monkeypatch.delenv("CI", raising=False)
    configure_logging()

    line = _log_one_event(capsys)

    with pytest.raises(json.JSONDecodeError):
        json.loads(line)


def test_configure_logging_writes_log_lines_to_stderr_not_stdout(monkeypatch, capsys):
    monkeypatch.setenv("LOG_FORMAT", "json")
    configure_logging()
    capsys.readouterr()

    structlog.get_logger().info("case_completed", case_id="APP-001")

    captured = capsys.readouterr()
    assert (captured.out, "case_completed" in captured.err) == ("", True)
