"""Credit bureau adapter: the credit tier for a license number.

Risk scoring depends on the ``CreditBureau`` protocol (adapter pattern). ``MockCreditBureau``
reads ``data/mock_credit_bureau.json`` and can simulate timeouts: for a license in
``fail_times``, the first N calls raise CreditBureauTimeoutError, then calls succeed (used for
the APP-004 / APP-005 failure demos). It never sleeps, so tests stay fast.
"""

import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel

from underwriting_pipeline.case_record import CreditTier
from underwriting_pipeline.data_sources import SourceRecordNotFoundError

DEFAULT_CREDIT_BUREAU_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "mock_credit_bureau.json"
)


class CreditReport(BaseModel):
    """The credit bureau's answer for one license number."""

    credit_tier: CreditTier


class CreditBureauTimeoutError(TimeoutError):
    """The credit bureau did not answer in time (a temporary error, safe to retry)."""


class CreditBureau(Protocol):
    """The interface risk scoring depends on. MockCreditBureau and test fakes satisfy it."""

    def get_credit_report(self, license_number: str) -> CreditReport: ...


class MockCreditBureau:
    """CreditBureau backed by a JSON file (loaded once), with a per-license timeout fault flag."""

    def __init__(
        self,
        path: Path | str | None = None,
        fail_times: Mapping[str, int] | None = None,
    ) -> None:
        self.path = Path(path) if path is not None else DEFAULT_CREDIT_BUREAU_PATH
        self._reports: dict[str, dict] = json.loads(self.path.read_text(encoding="utf-8"))
        self._fail_times = dict(fail_times or {})
        self._calls: Counter[str] = Counter()

    @property
    def fail_times(self) -> dict[str, int]:
        """How many calls per license time out before calls succeed (a copy; read-only)."""
        return dict(self._fail_times)

    def get_credit_report(self, license_number: str) -> CreditReport:
        self._calls[license_number] += 1
        if self._calls[license_number] <= self._fail_times.get(license_number, 0):
            raise CreditBureauTimeoutError(
                f"Credit bureau timed out for license number '{license_number}' "
                f"(call {self._calls[license_number]})"
            )
        if license_number not in self._reports:
            raise SourceRecordNotFoundError(
                f"No credit report for license number '{license_number}'"
            )
        return CreditReport.model_validate(self._reports[license_number])
