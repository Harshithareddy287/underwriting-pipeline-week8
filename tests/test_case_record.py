"""Tests for the shared state store: section models, CaseRecord ownership and CaseStore."""

from datetime import date

import pytest
from pydantic import ValidationError

from underwriting_pipeline.case_record import (
    Applicant,
    CaseRecord,
    CaseStatus,
    CaseStore,
    ClaimsHistory,
    Decision,
    DrivingRecord,
    Enrichment,
    RiskAssessment,
    SectionOwnershipError,
    VehicleRating,
)


def make_applicant() -> Applicant:
    return Applicant(
        full_name="Jordan Lee",
        date_of_birth=date(1985, 4, 12),
        license_number="D1234567",
        license_state="OH",
        years_licensed=20,
        vehicle_year=2021,
        vehicle_make="Toyota",
        vehicle_model="Camry",
        annual_mileage=12000,
        missing_fields=[],
    )


def make_enrichment() -> Enrichment:
    return Enrichment(
        driving_record=DrivingRecord(violations=0, at_fault_accidents=0, dui_count=0),
        claims_history=ClaimsHistory(claims_count=0, total_paid=0),
        vehicle_rating=VehicleRating(safety_rating=5, theft_risk="low"),
        risk_flags=[],
    )


def make_risk() -> RiskAssessment:
    return RiskAssessment(
        credit_tier="good",
        risk_score=0.2,
        risk_factors=["experienced driver"],
        confidence=0.9,
    )


def make_decision() -> Decision:
    return Decision(decision="APPROVE", rationale="Clean record, low risk score.")


# --- Section models -------------------------------------------------------------------------


def test_section_models_accept_valid_data():
    applicant = make_applicant()
    enrichment = make_enrichment()
    risk = make_risk()
    decision = make_decision()

    assert applicant.license_number == "D1234567"
    assert applicant.missing_fields == []
    assert enrichment.driving_record.dui_count == 0
    assert enrichment.claims_history.claims_count == 0
    assert enrichment.vehicle_rating == VehicleRating(safety_rating=5, theft_risk="low")
    assert risk.credit_tier == "good"
    assert risk.risk_score == 0.2
    assert risk.confidence == 0.9
    assert decision.decision == "APPROVE"


def test_enrichment_has_no_credit_tier():
    # The credit check happens inside risk scoring, not enrichment.
    assert "credit_tier" not in Enrichment.model_fields


def test_enrichment_vehicle_rating_may_be_none():
    # Unknown vehicle (e.g. APP-006): no rating to look up.
    enrichment = Enrichment(
        driving_record=DrivingRecord(violations=0, at_fault_accidents=0, dui_count=0),
        claims_history=ClaimsHistory(claims_count=0, total_paid=0),
        vehicle_rating=None,
        risk_flags=[],
    )

    assert enrichment.vehicle_rating is None


@pytest.mark.parametrize(
    ("model", "fields"),
    [
        (DrivingRecord, {"violations": -1, "at_fault_accidents": 0, "dui_count": 0}),
        (DrivingRecord, {"violations": 0, "at_fault_accidents": -1, "dui_count": 0}),
        (DrivingRecord, {"violations": 0, "at_fault_accidents": 0, "dui_count": -1}),
        (ClaimsHistory, {"claims_count": -1, "total_paid": 0}),
        (ClaimsHistory, {"claims_count": 0, "total_paid": -100.0}),
    ],
)
def test_negative_counts_are_rejected(model, fields):
    with pytest.raises(ValidationError):
        model(**fields)


@pytest.mark.parametrize("safety_rating", [0, 6])
def test_safety_rating_outside_one_to_five_is_rejected(safety_rating):
    with pytest.raises(ValidationError):
        VehicleRating(safety_rating=safety_rating, theft_risk="low")


def test_theft_risk_outside_low_medium_high_is_rejected():
    with pytest.raises(ValidationError):
        VehicleRating(safety_rating=5, theft_risk="extreme")


@pytest.mark.parametrize("credit_tier", ["excellent", "good", "fair", "poor"])
def test_risk_assessment_accepts_each_credit_tier(credit_tier):
    risk = RiskAssessment(credit_tier=credit_tier, risk_score=0.5, risk_factors=[], confidence=0.5)
    assert risk.credit_tier == credit_tier


@pytest.mark.parametrize(
    ("field_name", "value"),
    [("risk_score", -0.01), ("risk_score", 1.01), ("confidence", 1.5)],
)
def test_risk_assessment_rejects_values_outside_zero_to_one(field_name, value):
    fields = {"credit_tier": "good", "risk_score": 0.5, "risk_factors": [], "confidence": 0.5}
    fields[field_name] = value
    with pytest.raises(ValidationError):
        RiskAssessment(**fields)


def test_decision_rejects_unknown_value():
    with pytest.raises(ValidationError):
        Decision(decision="MAYBE", rationale="Not a valid decision.")


@pytest.mark.parametrize("coverage_requested", ["full", "liability", None])
def test_applicant_accepts_normalized_coverage(coverage_requested):
    applicant = Applicant(coverage_requested=coverage_requested)

    assert applicant.coverage_requested == coverage_requested


@pytest.mark.parametrize("coverage_requested", ["full coverage", "Full", "premium"])
def test_applicant_rejects_unnormalized_coverage(coverage_requested):
    with pytest.raises(ValidationError):
        Applicant(coverage_requested=coverage_requested)


# --- CaseRecord ------------------------------------------------------------------------------


def test_case_record_starts_new_with_empty_sections():
    record = CaseRecord(case_id="APP-001", raw_application={"name": "Jordan Lee"})

    assert record.status == CaseStatus.NEW
    assert record.escalation_reason is None
    assert record.applicant is None
    assert record.enrichment is None
    assert record.risk is None
    assert record.decision is None
    assert isinstance(record.trace_id, str) and record.trace_id


@pytest.mark.parametrize(
    ("agent_name", "section_name", "make_value"),
    [
        ("intake_agent", "applicant", make_applicant),
        ("enrichment_agent", "enrichment", make_enrichment),
        ("risk_scoring_agent", "risk", make_risk),
        ("recommendation_agent", "decision", make_decision),
    ],
)
def test_write_section_succeeds_for_owning_agent(agent_name, section_name, make_value):
    record = CaseRecord(case_id="APP-001", raw_application={})
    value = make_value()

    record.write_section(agent_name, section_name, value)

    assert getattr(record, section_name) == value


@pytest.mark.parametrize(
    ("agent_name", "section_name", "value"),
    [
        ("intake_agent", "risk", make_risk()),
        ("enrichment_agent", "applicant", make_applicant()),
        ("recommendation_agent", "risk", make_risk()),
        ("risk_scoring_agent", "status", CaseStatus.COMPLETED),
    ],
)
def test_write_section_rejects_other_agents_section(agent_name, section_name, value):
    record = CaseRecord(case_id="APP-001", raw_application={})

    with pytest.raises(SectionOwnershipError):
        record.write_section(agent_name, section_name, value)

    assert record.status == CaseStatus.NEW
    assert record.applicant is None
    assert record.risk is None


def test_write_section_validates_value_type():
    record = CaseRecord(case_id="APP-001", raw_application={})

    with pytest.raises(ValidationError):
        record.write_section("intake_agent", "applicant", make_enrichment())


def test_escalate_sets_needs_human_review_and_reason():
    record = CaseRecord(case_id="APP-004", raw_application={})

    record.escalate("credit bureau timed out after 3 attempts")

    assert record.status == CaseStatus.NEEDS_HUMAN_REVIEW
    assert record.escalation_reason == "credit bureau timed out after 3 attempts"


# --- CaseStore -------------------------------------------------------------------------------


def test_case_store_save_and_load_round_trip(tmp_path):
    store = CaseStore(tmp_path)
    record = CaseRecord(case_id="APP-001", raw_application={"name": "Jordan Lee"})
    record.write_section("intake_agent", "applicant", make_applicant())
    record.write_section("enrichment_agent", "enrichment", make_enrichment())
    record.write_section("risk_scoring_agent", "risk", make_risk())
    record.write_section("recommendation_agent", "decision", make_decision())

    saved_path = store.save(record)
    loaded = store.load("APP-001")

    assert saved_path == tmp_path / "APP-001.json"
    assert saved_path.exists()
    assert loaded == record
