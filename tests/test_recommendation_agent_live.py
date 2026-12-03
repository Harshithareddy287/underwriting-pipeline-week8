"""Live tests: recommendation_agent with the real model. Run locally with `pytest -m live -v -rs`.

Inputs are hardcoded (no other agent is called). Each case is sent to the model once per module
(cached), so there are three real calls.
"""

from datetime import date
from functools import cache

import pytest

from underwriting_pipeline.agents.recommendation_agent import recommendation_agent
from underwriting_pipeline.case_record import (
    Applicant,
    CaseStatus,
    ClaimsHistory,
    DrivingRecord,
    Enrichment,
    RiskAssessment,
    VehicleRating,
)

pytestmark = pytest.mark.live

REQUIRED_ENV_VARS = [
    "ANTHROPIC_FOUNDRY_API_KEY",
    "ANTHROPIC_FOUNDRY_BASE_URL",
    "UNDERWRITING_MODEL_RECOMMENDATION",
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
        RiskAssessment(
            credit_tier="excellent",
            risk_score=0.15,
            risk_factors=["clean driving record", "20 years licensed", "excellent credit"],
            confidence=0.9,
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
        RiskAssessment(
            credit_tier="fair",
            risk_score=0.50,
            risk_factors=["2 years licensed", "one moving violation", "28,000 annual miles"],
            confidence=0.8,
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
        RiskAssessment(
            credit_tier="poor",
            risk_score=0.85,
            risk_factors=["DUI", "two at-fault accidents", "3 claims", "poor credit"],
            confidence=0.9,
        ),
    ),
}


@pytest.fixture(scope="module")
def real_recommendation(skip_without_env):
    skip_without_env(REQUIRED_ENV_VARS)

    @cache
    def _run(application_id: str):
        applicant, enrichment, risk = CASES[application_id]
        return recommendation_agent(applicant, enrichment, risk, CaseStatus.IN_PROGRESS)

    return _run


# ---------- recommendation_agent: real model ----------


def test_real_recommendation_agent_clean_low_score_returns_approve(real_recommendation):
    decision = real_recommendation("APP-001")

    assert decision.decision == "APPROVE"


def test_real_recommendation_agent_dui_high_score_returns_deny(real_recommendation):
    decision = real_recommendation("APP-003")

    assert decision.decision == "DENY"


def test_real_recommendation_agent_borderline_score_returns_refer(real_recommendation):
    decision = real_recommendation("APP-002")

    assert decision.decision == "REFER"
