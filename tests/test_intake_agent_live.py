"""Live tests: intake_agent with the real model. Run locally with `pytest -m live -v -rs`.

Each application is sent to the model once per module (cached), so there are three real calls.
"""

from datetime import date
from functools import cache

import pytest

from underwriting_pipeline.agents.intake_agent import intake_agent
from underwriting_pipeline.case_record import Applicant

pytestmark = pytest.mark.live

REQUIRED_ENV_VARS = [
    "ANTHROPIC_FOUNDRY_API_KEY",
    "ANTHROPIC_FOUNDRY_BASE_URL",
    "UNDERWRITING_MODEL_INTAKE",
]

# Vehicle make/model are compared lowercase; mileage within 5% (pytest.approx inside the dict).
APP_001_KEY_FIELDS = {
    "full_name": "Jane Doe",
    "date_of_birth": date(1985, 3, 15),
    "years_licensed": 20,
    "vehicle_year": 2019,
    "vehicle_make": "honda",
    "vehicle_model": "civic",
    "annual_mileage": pytest.approx(12000, rel=0.05),
    "coverage_requested": "full",
    "missing_fields": [],
}

APP_008_KEY_FIELDS = {
    "full_name": "Maria Garcia",
    "date_of_birth": date(1985, 3, 15),
    "years_licensed": 20,
    "vehicle_year": 2020,
    "vehicle_make": "toyota",
    "vehicle_model": "camry",
    "annual_mileage": pytest.approx(20000, rel=0.05),
    "coverage_requested": "full",
    "missing_fields": [],
}

APP_006_REQUIRED_MISSING = {"date_of_birth", "vehicle_year", "vehicle_make", "vehicle_model"}


def _key_fields(applicant: Applicant) -> dict:
    return {
        "full_name": applicant.full_name,
        "date_of_birth": applicant.date_of_birth,
        "years_licensed": applicant.years_licensed,
        "vehicle_year": applicant.vehicle_year,
        "vehicle_make": (applicant.vehicle_make or "").lower(),
        "vehicle_model": (applicant.vehicle_model or "").lower(),
        "annual_mileage": applicant.annual_mileage,
        "coverage_requested": applicant.coverage_requested,
        "missing_fields": applicant.missing_fields,
    }


@pytest.fixture(scope="module")
def real_intake(skip_without_env, applications_by_id):
    skip_without_env(REQUIRED_ENV_VARS)

    @cache
    def _run(application_id: str) -> Applicant:
        return intake_agent(applications_by_id[application_id])

    return _run


# ---------- intake_agent: real model ----------


def test_real_intake_agent_clean_application_normalizes_key_fields(real_intake):
    applicant = real_intake("APP-001")

    assert _key_fields(applicant) == APP_001_KEY_FIELDS


def test_real_intake_agent_very_messy_application_normalizes_key_fields(real_intake):
    applicant = real_intake("APP-008")

    assert _key_fields(applicant) == APP_008_KEY_FIELDS


def test_real_intake_agent_incomplete_application_lists_dob_and_vehicle_as_missing(real_intake):
    applicant = real_intake("APP-006")

    assert APP_006_REQUIRED_MISSING <= set(applicant.missing_fields)
