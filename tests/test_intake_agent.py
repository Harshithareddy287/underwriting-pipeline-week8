"""Unit tests for intake_agent with FakeLLMClient (no real API)."""

from datetime import date

from underwriting_pipeline.agents.intake_agent import intake_agent
from underwriting_pipeline.case_record import Applicant
from underwriting_pipeline.llm_client import FakeLLMClient

# Hardcoded, APP-001-style messy input (not loaded from data/).
RAW_APPLICATION = {
    "application_id": "APP-001",
    "name": "jane DOE",
    "dob": "03/15/1985",
    "license_number": "TX-D1000001",
    "license_state": "tx",
    "years_licensed": "20 years",
    "vehicle": "2019 honda civic",
    "annual_mileage": "12k miles",
    "coverage_requested": "full coverage",
}

VEHICLE_FIELDS = ["vehicle_year", "vehicle_make", "vehicle_model"]


def normalized_applicant(**overrides) -> Applicant:
    fields = {
        "full_name": "Jane Doe",
        "date_of_birth": date(1985, 3, 15),
        "license_number": "TX-D1000001",
        "license_state": "TX",
        "years_licensed": 20,
        "vehicle_year": 2019,
        "vehicle_make": "Honda",
        "vehicle_model": "Civic",
        "annual_mileage": 12000,
        "coverage_requested": "full",
        "missing_fields": [],
    }
    fields.update(overrides)
    return Applicant(**fields)


def test_intake_agent_normalizes_messy_application():
    llm = FakeLLMClient(responses={"intake_agent": normalized_applicant()})

    applicant = intake_agent(RAW_APPLICATION, llm=llm)

    assert applicant.full_name == "Jane Doe"
    assert applicant.date_of_birth == date(1985, 3, 15)
    assert applicant.license_number == "TX-D1000001"
    assert applicant.license_state == "TX"
    assert applicant.years_licensed == 20
    assert applicant.vehicle_year == 2019
    assert applicant.vehicle_make == "Honda"
    assert applicant.vehicle_model == "Civic"
    assert applicant.annual_mileage == 12000
    assert applicant.coverage_requested == "full"
    assert applicant.missing_fields == []


def test_intake_agent_computes_missing_fields_from_none_values():
    # The LLM leaves fields empty but claims nothing is missing; the agent must not trust that.
    canned = normalized_applicant(
        date_of_birth=None,
        vehicle_year=None,
        vehicle_make=None,
        vehicle_model=None,
        missing_fields=[],
    )
    llm = FakeLLMClient(responses={"intake_agent": canned})

    applicant = intake_agent(RAW_APPLICATION, llm=llm)

    assert set(applicant.missing_fields) == {"date_of_birth", *VEHICLE_FIELDS}


def test_intake_agent_ignores_missing_fields_claimed_by_llm():
    # Every field is present, so a field the LLM lists as missing is dropped.
    llm = FakeLLMClient(
        responses={"intake_agent": normalized_applicant(missing_fields=["full_name"])}
    )

    applicant = intake_agent(RAW_APPLICATION, llm=llm)

    assert applicant.missing_fields == []


def test_intake_agent_makes_one_llm_call_with_raw_values_in_prompt():
    llm = FakeLLMClient(responses={"intake_agent": normalized_applicant()})

    intake_agent(RAW_APPLICATION, llm=llm)

    assert len(llm.calls) == 1
    call = llm.calls[0]
    assert call.agent_name == "intake_agent"
    assert call.response_model is Applicant
    for value in RAW_APPLICATION.values():
        assert value in call.user_prompt
