"""Intake agent: normalizes a raw personal auto application into an Applicant.

The LLM does the normalization. The code decides ``missing_fields`` (guardrail): every
required field the LLM left as null, regardless of what the LLM claims.
"""

import json
from typing import Any

from underwriting_pipeline.case_record import Applicant
from underwriting_pipeline.llm_client import LLM, LLMClient

AGENT_NAME = "intake_agent"

REQUIRED_FIELDS: tuple[str, ...] = tuple(
    name for name in Applicant.model_fields if name != "missing_fields"
)

INTAKE_SYSTEM_PROMPT = f"""\
You normalize a raw personal auto insurance application into the Applicant JSON schema below.

Rules:
- full_name: proper case, extra spaces removed (e.g. "  MARIA   GARCIA " -> "Maria Garcia").
- date_of_birth: ISO date YYYY-MM-DD (e.g. "03/15/1985" or "15-Mar-1985" -> "1985-03-15").
- license_number: as given, trimmed.
- license_state: 2-letter US state code in upper case (e.g. "tx" or "Texas" -> "TX").
- years_licensed and annual_mileage: integers (e.g. "12k miles" -> 12000,
  "TWENTY THOUSAND MILES" -> 20000, "TWENTY" -> 20, "25 yrs" -> 25).
- Split the vehicle into vehicle_year (integer), vehicle_make and vehicle_model (proper case,
  e.g. "2020   TOYOTA camry" -> 2020, "Toyota", "Camry").
- coverage_requested: "full" (e.g. "full coverage", "Full") or "liability".
- Use null for anything missing, empty or unclear. Never guess a value.
- missing_fields: return an empty list; it is computed separately.

Reply with only a JSON object that matches this schema:
{json.dumps(Applicant.model_json_schema(), indent=2)}
"""


def intake_agent(raw_application: dict[str, Any], llm: LLM | None = None) -> Applicant:
    """Normalize ``raw_application`` into an Applicant with one LLM call.

    ``llm=None`` creates a real LLMClient. ``missing_fields`` is recomputed in code from the
    fields the LLM returned as None; the LLM's own list is ignored.
    """
    llm = llm if llm is not None else LLMClient()
    response = llm.complete(
        agent_name=AGENT_NAME,
        system_prompt=INTAKE_SYSTEM_PROMPT,
        user_prompt=json.dumps(raw_application, indent=2, ensure_ascii=False),
        response_model=Applicant,
    )
    applicant = response.parsed
    missing_fields = sorted(name for name in REQUIRED_FIELDS if getattr(applicant, name) is None)
    return applicant.model_copy(update={"missing_fields": missing_fields})
