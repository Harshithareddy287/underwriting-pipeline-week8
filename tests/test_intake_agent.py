"""Unit tests for intake_agent (FakeLLMClient, no real API)."""

from datetime import date

import pytest

from underwriting_pipeline.agents.intake_agent import intake_agent
from underwriting_pipeline.case_record import Applicant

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

EXPECTED_FIELDS = [
    ("full_name", "Jane Doe"),
    ("date_of_birth", date(1985, 3, 15)),
    ("license_number", "TX-D1000001"),
    ("license_state", "TX"),
    ("years_licensed", 20),
    ("vehicle_year", 2019),
    ("vehicle_make", "Honda"),
    ("vehicle_model", "Civic"),
    ("annual_mileage", 12000),
    ("coverage_requested", "full"),
    ("missing_fields", []),
]

EMPTY_FIELDS = {"date_of_birth", "vehicle_year", "vehicle_make", "vehicle_model"}


def _normalized_applicant(**overrides) -> Applicant:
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


# ---------- intake_agent: normalization ----------


@pytest.mark.parametrize(
    ("field_name", "expected"), EXPECTED_FIELDS, ids=[name for name, _ in EXPECTED_FIELDS]
)
def test_intake_agent_messy_application_normalizes_field(fake_llm, field_name, expected):
    llm = fake_llm({"intake_agent": _normalized_applicant()})

    applicant = intake_agent(RAW_APPLICATION, llm=llm)

    assert getattr(applicant, field_name) == expected


# ---------- intake_agent: missing-fields guardrail ----------


def test_intake_agent_llm_leaves_fields_empty_lists_them_as_missing(fake_llm):
    # The LLM leaves fields empty but claims nothing is missing; the agent must not trust that.
    canned = _normalized_applicant(**dict.fromkeys(EMPTY_FIELDS), missing_fields=[])
    llm = fake_llm({"intake_agent": canned})

    applicant = intake_agent(RAW_APPLICATION, llm=llm)

    assert set(applicant.missing_fields) == EMPTY_FIELDS


def test_intake_agent_llm_claims_missing_field_returns_empty_missing_fields(fake_llm):
    # Every field is present, so a field the LLM lists as missing is dropped.
    llm = fake_llm({"intake_agent": _normalized_applicant(missing_fields=["full_name"])})

    applicant = intake_agent(RAW_APPLICATION, llm=llm)

    assert applicant.missing_fields == []


# ---------- intake_agent: LLM wiring ----------


def test_intake_agent_one_application_makes_one_llm_call(fake_llm):
    llm = fake_llm({"intake_agent": _normalized_applicant()})

    intake_agent(RAW_APPLICATION, llm=llm)

    assert len(llm.calls) == 1


def test_intake_agent_calls_llm_as_intake_agent(fake_llm):
    llm = fake_llm({"intake_agent": _normalized_applicant()})

    intake_agent(RAW_APPLICATION, llm=llm)

    assert llm.calls[0].agent_name == "intake_agent"


def test_intake_agent_requests_applicant_response_model(fake_llm):
    llm = fake_llm({"intake_agent": _normalized_applicant()})

    intake_agent(RAW_APPLICATION, llm=llm)

    assert llm.calls[0].response_model is Applicant


@pytest.mark.parametrize("raw_key", list(RAW_APPLICATION), ids=list(RAW_APPLICATION))
def test_intake_agent_sends_raw_value_in_user_prompt(fake_llm, raw_key):
    llm = fake_llm({"intake_agent": _normalized_applicant()})

    intake_agent(RAW_APPLICATION, llm=llm)

    assert RAW_APPLICATION[raw_key] in llm.calls[0].user_prompt
