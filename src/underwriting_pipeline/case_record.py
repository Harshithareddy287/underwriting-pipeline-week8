"""Shared state store: one CaseRecord per application, with section ownership enforced in code.

Agents return their own section; the orchestrator writes it with ``CaseRecord.write_section``,
which checks that the agent owns the section and validates the value (Pydantic). Only the
orchestrator sets ``status`` and ``escalation_reason`` (via ``escalate``).
"""

import uuid
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

CreditTier = Literal["excellent", "good", "fair", "poor"]
DecisionValue = Literal["APPROVE", "DENY", "REFER"]
TheftRisk = Literal["low", "medium", "high"]
CoverageType = Literal["full", "liability"]


class CaseStatus(StrEnum):
    NEW = "NEW"
    IN_PROGRESS = "IN_PROGRESS"
    COMPLETED = "COMPLETED"
    NEEDS_HUMAN_REVIEW = "NEEDS_HUMAN_REVIEW"


class SectionOwnershipError(Exception):
    """Raised when an agent writes a section it does not own."""


class Applicant(BaseModel):
    """Normalized application fields (written by intake_agent).

    Fields are optional because an incomplete application is valid input: intake lists what is
    absent in ``missing_fields`` and the orchestrator routes the case to a person.
    """

    full_name: str | None = None
    date_of_birth: date | None = None
    license_number: str | None = None
    license_state: str | None = None
    years_licensed: int | None = Field(default=None, ge=0)
    vehicle_year: int | None = None
    vehicle_make: str | None = None
    vehicle_model: str | None = None
    annual_mileage: int | None = Field(default=None, ge=0)
    coverage_requested: CoverageType | None = None
    missing_fields: list[str] = Field(default_factory=list)


class DrivingRecord(BaseModel):
    """Driving record for one license number (mock motor vehicle record)."""

    violations: int = Field(ge=0)
    at_fault_accidents: int = Field(ge=0)
    dui_count: int = Field(ge=0)


class ClaimsHistory(BaseModel):
    """Prior insurance claims for one license number."""

    claims_count: int = Field(ge=0)
    total_paid: float = Field(ge=0)


class VehicleRating(BaseModel):
    """Safety and theft rating for one vehicle (year, make and model)."""

    safety_rating: int = Field(ge=1, le=5)
    theft_risk: TheftRisk


class Enrichment(BaseModel):
    """External records and the risk flags drawn from them (written by enrichment_agent).

    ``vehicle_rating`` is None when the vehicle is unknown (for example, missing from the
    application).
    """

    driving_record: DrivingRecord
    claims_history: ClaimsHistory
    vehicle_rating: VehicleRating | None
    risk_flags: list[str] = Field(default_factory=list)


class RiskAssessment(BaseModel):
    """Credit tier and risk score on a 0.0-1.0 scale (written by risk_scoring_agent)."""

    credit_tier: CreditTier
    risk_score: float = Field(ge=0.0, le=1.0)
    risk_factors: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


class Decision(BaseModel):
    """Final recommendation (written by recommendation_agent)."""

    decision: DecisionValue
    rationale: str


SECTION_OWNERS: dict[str, str] = {
    "applicant": "intake_agent",
    "enrichment": "enrichment_agent",
    "risk": "risk_scoring_agent",
    "decision": "recommendation_agent",
}


def new_trace_id() -> str:
    return uuid.uuid4().hex


class CaseRecord(BaseModel):
    """The whole case for one application: input, each agent's section, and status."""

    model_config = ConfigDict(validate_assignment=True)

    case_id: str
    trace_id: str = Field(default_factory=new_trace_id)
    raw_application: dict[str, Any] = Field(default_factory=dict)
    status: CaseStatus = CaseStatus.NEW
    escalation_reason: str | None = None
    applicant: Applicant | None = None
    enrichment: Enrichment | None = None
    risk: RiskAssessment | None = None
    decision: Decision | None = None

    def write_section(self, agent_name: str, section_name: str, value: BaseModel) -> None:
        """Write ``value`` to ``section_name`` if ``agent_name`` owns it; validate on write."""
        owner = SECTION_OWNERS.get(section_name)
        if owner is None:
            raise SectionOwnershipError(f"'{section_name}' is not an agent-writable section")
        if owner != agent_name:
            raise SectionOwnershipError(
                f"{agent_name} cannot write '{section_name}' (owned by {owner})"
            )
        setattr(self, section_name, value)

    def escalate(self, reason: str) -> None:
        """Send the case to a person: status NEEDS_HUMAN_REVIEW with the reason recorded."""
        self.status = CaseStatus.NEEDS_HUMAN_REVIEW
        self.escalation_reason = reason


class CaseStore:
    """Saves and loads case records as ``<directory>/<case_id>.json``."""

    def __init__(self, directory: Path | str = "cases") -> None:
        self.directory = Path(directory)

    def path_for(self, case_id: str) -> Path:
        return self.directory / f"{case_id}.json"

    def save(self, record: CaseRecord) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.path_for(record.case_id)
        path.write_text(record.model_dump_json(indent=2), encoding="utf-8")
        return path

    def load(self, case_id: str) -> CaseRecord:
        text = self.path_for(case_id).read_text(encoding="utf-8")
        return CaseRecord.model_validate_json(text)
