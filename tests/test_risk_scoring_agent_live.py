"""Live tests: risk_scoring_agent with the real model. Run locally with `pytest -m live -v -rs`.

Applicant and enrichment are built directly (matching data/mock_sources.json), so no intake or
enrichment call is made; the credit tier comes from the real MockCreditBureau. Each application
is scored once per module (cached), so there are three real calls.
"""

from datetime import date
from functools import cache

import pytest

from underwriting_pipeline.agents.risk_scoring_agent import risk_scoring_agent
from underwriting_pipeline.case_record import (
    Applicant,
    ClaimsHistory,
    DrivingRecord,
    Enrichment,
    VehicleRating,
)

pytestmark = pytest.mark.live

REQUIRED_ENV_VARS = [
    "ANTHROPIC_FOUNDRY_API_KEY",
    "ANTHROPIC_FOUNDRY_BASE_URL",
    "UNDERWRITING_MODEL_RISK_SCORING",
]

CASES = {
    "APP-001": (
        Applicant(
            full_name="Jane Doe",
            date_of_birth=date(1985, 3, 15),
            license_number="TX-D1000001",
            license_state="TX",
            years_licensed=20,
            vehicle_year=2019,
            vehicle_make="Honda",
            vehicle_model="Civic",
            annual_mileage=12000,
            coverage_requested="full",
        ),
        Enrichment(
            driving_record=DrivingRecord(violations=0, at_fault_accidents=0, dui_count=0),
            claims_history=ClaimsHistory(claims_count=0, total_paid=0),
            vehicle_rating=VehicleRating(safety_rating=5, theft_risk="medium"),
            risk_flags=[],
        ),
    ),
    "APP-002": (
        Applicant(
            full_name="Kevin Brooks",
            date_of_birth=date(2001, 6, 2),
            license_number="TX-D1000002",
            license_state="TX",
            years_licensed=2,
            vehicle_year=2018,
            vehicle_make="Toyota",
            vehicle_model="Corolla",
            annual_mileage=28000,
            coverage_requested="full",
        ),
        Enrichment(
            driving_record=DrivingRecord(violations=1, at_fault_accidents=0, dui_count=0),
            claims_history=ClaimsHistory(claims_count=0, total_paid=0),
            vehicle_rating=VehicleRating(safety_rating=5, theft_risk="low"),
            risk_flags=["moving_violation"],
        ),
    ),
    "APP-003": (
        Applicant(
            full_name="Robert Hale",
            date_of_birth=date(1979, 11, 9),
            license_number="TX-D1000003",
            license_state="TX",
            years_licensed=25,
            vehicle_year=2016,
            vehicle_make="Ford",
            vehicle_model="F-150",
            annual_mileage=15000,
            coverage_requested="liability",
        ),
        Enrichment(
            driving_record=DrivingRecord(violations=2, at_fault_accidents=2, dui_count=1),
            claims_history=ClaimsHistory(claims_count=3, total_paid=18500),
            vehicle_rating=VehicleRating(safety_rating=4, theft_risk="medium"),
            risk_flags=[
                "dui",
                "frequent_claims",
                "high_claims_paid",
                "moving_violation",
                "multiple_at_fault_accidents",
            ],
        ),
    ),
}


@pytest.fixture(scope="module")
def real_risk(skip_without_env):
    skip_without_env(REQUIRED_ENV_VARS)

    @cache
    def _run(application_id: str):
        applicant, enrichment = CASES[application_id]
        return risk_scoring_agent(applicant, enrichment)

    return _run


# ---------- risk_scoring_agent: real model ----------


def test_real_risk_scoring_agent_clean_driver_scores_below_0_35(real_risk):
    risk = real_risk("APP-001")

    assert risk.risk_score < 0.35


def test_real_risk_scoring_agent_dui_and_claims_scores_above_0_70(real_risk):
    risk = real_risk("APP-003")

    assert risk.risk_score > 0.70


def test_real_risk_scoring_agent_borderline_driver_scores_between_0_35_and_0_70(real_risk):
    risk = real_risk("APP-002")

    assert 0.35 <= risk.risk_score <= 0.70
