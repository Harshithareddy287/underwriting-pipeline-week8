"""Unit tests for MockCreditBureau (the mock credit bureau adapter, with a timeout fault flag)."""

import json
from contextlib import suppress

import pytest

from underwriting_pipeline.credit_bureau import (
    CreditBureauTimeoutError,
    CreditReport,
    MockCreditBureau,
)
from underwriting_pipeline.data_sources import SourceRecordNotFoundError

# Licenses that exist only in this file, so a hit proves the custom path was read.
FLAKY_LICENSE = "ZZ-TEST0001"
STEADY_LICENSE = "ZZ-TEST0002"
UNKNOWN_LICENSE = "ZZ-UNKNOWN99"

SAMPLE_CREDIT_BUREAU = {
    FLAKY_LICENSE: {"credit_tier": "fair"},
    STEADY_LICENSE: {"credit_tier": "good"},
}

FAILURES = 2

# APP-003's license in data/mock_credit_bureau.json ("poor", not a default-looking value).
DEFAULT_FILE_LICENSE = "TX-D1000003"


def _write_sample_file(tmp_path):
    path = tmp_path / "credit_bureau.json"
    path.write_text(json.dumps(SAMPLE_CREDIT_BUREAU), encoding="utf-8")
    return path


def _call_outcomes(bureau: MockCreditBureau, license_number: str, calls: int) -> list[str]:
    """Each call's outcome: "timeout" or the returned credit tier."""
    outcomes = []
    for _ in range(calls):
        try:
            outcomes.append(bureau.get_credit_report(license_number).credit_tier)
        except CreditBureauTimeoutError:
            outcomes.append("timeout")
    return outcomes


def _use_up_failures(bureau: MockCreditBureau, license_number: str, failures: int) -> None:
    for _ in range(failures):
        with suppress(CreditBureauTimeoutError):
            bureau.get_credit_report(license_number)


@pytest.fixture
def sample_path(tmp_path):
    return _write_sample_file(tmp_path)


# ---------- MockCreditBureau: file location ----------


def test_mock_credit_bureau_default_path_reads_mock_credit_bureau_file():
    bureau = MockCreditBureau()

    report = bureau.get_credit_report(DEFAULT_FILE_LICENSE)

    assert report.credit_tier == "poor"


def test_mock_credit_bureau_custom_path_known_license_returns_credit_report(sample_path):
    bureau = MockCreditBureau(sample_path)

    report = bureau.get_credit_report(STEADY_LICENSE)

    assert report == CreditReport(credit_tier="good")


def test_mock_credit_bureau_unknown_license_raises_not_found(sample_path):
    bureau = MockCreditBureau(sample_path)

    with pytest.raises(SourceRecordNotFoundError, match=UNKNOWN_LICENSE):
        bureau.get_credit_report(UNKNOWN_LICENSE)


# ---------- MockCreditBureau: timeout fault flag ----------


def test_credit_bureau_timeout_error_is_a_timeout_error():
    assert issubclass(CreditBureauTimeoutError, TimeoutError)


def test_mock_credit_bureau_fail_times_n_first_n_calls_time_out(sample_path):
    bureau = MockCreditBureau(sample_path, fail_times={FLAKY_LICENSE: FAILURES})

    outcomes = _call_outcomes(bureau, FLAKY_LICENSE, FAILURES)

    assert outcomes == ["timeout"] * FAILURES


def test_mock_credit_bureau_fail_times_n_call_n_plus_1_returns_report(sample_path):
    bureau = MockCreditBureau(sample_path, fail_times={FLAKY_LICENSE: FAILURES})
    _use_up_failures(bureau, FLAKY_LICENSE, FAILURES)

    report = bureau.get_credit_report(FLAKY_LICENSE)

    assert report == CreditReport(credit_tier="fair")


def test_mock_credit_bureau_fail_times_other_license_returns_report(sample_path):
    bureau = MockCreditBureau(sample_path, fail_times={FLAKY_LICENSE: FAILURES})

    report = bureau.get_credit_report(STEADY_LICENSE)

    assert report == CreditReport(credit_tier="good")
