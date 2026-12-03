"""Enrichment agent: gathers external records for an applicant and draws risk flags from them.

Code fetches the driving record, claims history and vehicle rating from DataSources (never from
the LLM). The LLM interprets those records into risk flags from a fixed vocabulary. Guardrails in
code: "dui" is always present when dui_count > 0, "unknown_vehicle" is always present when the
vehicle has no rating, and the final flags are de-duplicated and sorted.
"""

import json
from typing import Literal

from pydantic import BaseModel, Field

from underwriting_pipeline.case_record import Applicant, Enrichment
from underwriting_pipeline.data_sources import DataSources, JsonDataSources
from underwriting_pipeline.llm_client import LLM, LLMClient

AGENT_NAME = "enrichment_agent"

RiskFlag = Literal[
    "dui",
    "at_fault_accident",
    "multiple_at_fault_accidents",
    "moving_violation",
    "frequent_claims",
    "high_claims_paid",
    "high_theft_vehicle",
    "low_safety_rating",
    "unknown_vehicle",
]


class RiskFlags(BaseModel):
    """The LLM's reply: risk flags from the fixed vocabulary only."""

    risk_flags: list[RiskFlag] = Field(default_factory=list)


ENRICHMENT_SYSTEM_PROMPT = """\
You review a personal auto insurance applicant's external records (driving record, claims
history and vehicle rating) and return the risk flags that apply.

Allowed flags and their rules:
- dui: driving_record.dui_count > 0
- at_fault_accident: driving_record.at_fault_accidents == 1
- multiple_at_fault_accidents: driving_record.at_fault_accidents >= 2
- moving_violation: driving_record.violations > 0
- frequent_claims: claims_history.claims_count >= 2
- high_claims_paid: claims_history.total_paid >= 10000
- high_theft_vehicle: vehicle_rating.theft_risk is "high"
- low_safety_rating: vehicle_rating.safety_rating <= 2
- unknown_vehicle: vehicle_rating is null (no rating for the vehicle)

Use only these flags. Return an empty list if none apply.
Reply with only a JSON object of the form {"risk_flags": ["<flag>", ...]}.
"""


def enrichment_agent(
    applicant: Applicant,
    llm: LLM | None = None,
    sources: DataSources | None = None,
) -> Enrichment:
    """Return the applicant's Enrichment: records from ``sources`` plus risk flags.

    ``llm=None`` creates a real LLMClient; ``sources=None`` uses JsonDataSources (the mock
    file). Raises ValueError if the applicant has no license number, before any lookup or LLM
    call. Errors from the sources and the LLM propagate unchanged. The applicant is not changed.
    """
    if applicant.license_number is None:
        raise ValueError("enrichment_agent needs applicant.license_number; it is None")

    sources = sources if sources is not None else JsonDataSources()
    driving_record = sources.get_driving_record(applicant.license_number)
    claims_history = sources.get_claims_history(applicant.license_number)
    vehicle_rating = sources.get_vehicle_rating(
        applicant.vehicle_year, applicant.vehicle_make, applicant.vehicle_model
    )

    records = {
        "driving_record": driving_record.model_dump(),
        "claims_history": claims_history.model_dump(),
        "vehicle_rating": vehicle_rating.model_dump() if vehicle_rating is not None else None,
    }
    llm = llm if llm is not None else LLMClient()
    response = llm.complete(
        agent_name=AGENT_NAME,
        system_prompt=ENRICHMENT_SYSTEM_PROMPT,
        user_prompt=json.dumps(records, indent=2),
        response_model=RiskFlags,
    )

    flags = set(response.parsed.risk_flags)
    if driving_record.dui_count > 0:
        flags.add("dui")
    if vehicle_rating is None:
        flags.add("unknown_vehicle")

    return Enrichment(
        driving_record=driving_record,
        claims_history=claims_history,
        vehicle_rating=vehicle_rating,
        risk_flags=sorted(flags),
    )
