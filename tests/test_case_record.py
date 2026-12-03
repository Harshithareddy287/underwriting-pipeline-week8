"""Unit tests for the shared state store: section models, CaseRecord ownership and CaseStore."""

from contextlib import suppress
from datetime import date
from operator import attrgetter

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

VALID_RISK_FIELDS = {
    "credit_tier": "good",
    "risk_score": 0.5,
    "risk_factors": [],
    "confidence": 0.5,
}


def _applicant() -> Applicant:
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


def _enrichment(**overrides) -> Enrichment:
    fields = {
        "driving_record": DrivingRecord(violations=0, at_fault_accidents=0, dui_count=0),
        "claims_history": ClaimsHistory(claims_count=0, total_paid=0),
        "vehicle_rating": VehicleRating(safety_rating=5, theft_risk="low"),
        "risk_flags": [],
    }
    fields.update(overrides)
    return Enrichment(**fields)


def _risk() -> RiskAssessment:
    return RiskAssessment(
        credit_tier="good",
        risk_score=0.2,
        risk_factors=["experienced driver"],
        confidence=0.9,
    )


def _decision() -> Decision:
    return Decision(decision="APPROVE", rationale="Clean record, low risk score.")


def _new_record(case_id: str = "APP-001") -> CaseRecord:
    return CaseRecord(case_id=case_id, raw_application={"name": "Jordan Lee"})


def _completed_record() -> CaseRecord:
    record = _new_record()
    record.write_section("intake_agent", "applicant", _applicant())
    record.write_section("enrichment_agent", "enrichment", _enrichment())
    record.write_section("risk_scoring_agent", "risk", _risk())
    record.write_section("recommendation_agent", "decision", _decision())
    return record


VALID_SECTION_FIELDS = [
    ("applicant.license_number", _applicant, "license_number", "D1234567"),
    ("applicant.missing_fields", _applicant, "missing_fields", []),
    ("enrichment.dui_count", _enrichment, "driving_record.dui_count", 0),
    ("enrichment.claims_count", _enrichment, "claims_history.claims_count", 0),
    (
        "enrichment.vehicle_rating",
        _enrichment,
        "vehicle_rating",
        VehicleRating(safety_rating=5, theft_risk="low"),
    ),
    ("risk.credit_tier", _risk, "credit_tier", "good"),
    ("decision.decision", _decision, "decision", "APPROVE"),
]

VALID_SECTION_SCORES = [
    ("risk.risk_score", "risk_score", 0.2),
    ("risk.confidence", "confidence", 0.9),
]

NEGATIVE_COUNTS = [
    ("violations", DrivingRecord, {"violations": -1, "at_fault_accidents": 0, "dui_count": 0}),
    (
        "at_fault_accidents",
        DrivingRecord,
        {"violations": 0, "at_fault_accidents": -1, "dui_count": 0},
    ),
    ("dui_count", DrivingRecord, {"violations": 0, "at_fault_accidents": 0, "dui_count": -1}),
    ("claims_count", ClaimsHistory, {"claims_count": -1, "total_paid": 0}),
    ("total_paid", ClaimsHistory, {"claims_count": 0, "total_paid": -100.0}),
]

OUT_OF_RANGE_RISK_VALUES = [
    ("risk_score_below_0", "risk_score", -0.01),
    ("risk_score_above_1", "risk_score", 1.01),
    ("confidence_above_1", "confidence", 1.5),
]

CREDIT_TIERS = ["excellent", "good", "fair", "poor"]
NORMALIZED_COVERAGE = ["full", "liability", None]
UNNORMALIZED_COVERAGE = ["full coverage", "Full", "premium"]

NEW_RECORD_INITIAL_VALUES = [
    ("status", CaseStatus.NEW),
    ("escalation_reason", None),
    ("applicant", None),
    ("enrichment", None),
    ("risk", None),
    ("decision", None),
]

OWNED_SECTIONS = [
    ("intake_agent", "applicant", _applicant),
    ("enrichment_agent", "enrichment", _enrichment),
    ("risk_scoring_agent", "risk", _risk),
    ("recommendation_agent", "decision", _decision),
]

FOREIGN_WRITES = [
    ("intake_agent", "risk", _risk),
    ("enrichment_agent", "applicant", _applicant),
    ("recommendation_agent", "risk", _risk),
    ("risk_scoring_agent", "status", lambda: CaseStatus.COMPLETED),
]
FOREIGN_WRITE_IDS = [f"{agent}->{section}" for agent, section, _ in FOREIGN_WRITES]


# ---------- section models ----------


@pytest.mark.parametrize(
    ("factory", "field_path", "expected"),
    [entry[1:] for entry in VALID_SECTION_FIELDS],
    ids=[entry[0] for entry in VALID_SECTION_FIELDS],
)
def test_section_model_valid_data_keeps_field_value(factory, field_path, expected):
    section = factory()

    value = attrgetter(field_path)(section)

    assert value == expected


@pytest.mark.parametrize(
    ("field_name", "expected"),
    [entry[1:] for entry in VALID_SECTION_SCORES],
    ids=[entry[0] for entry in VALID_SECTION_SCORES],
)
def test_risk_assessment_valid_data_keeps_score(field_name, expected):
    risk = _risk()

    assert getattr(risk, field_name) == pytest.approx(expected)


def test_enrichment_model_has_no_credit_tier_field():
    # The credit check happens inside risk scoring, not enrichment.
    field_names = Enrichment.model_fields

    assert "credit_tier" not in field_names


def test_enrichment_unknown_vehicle_accepts_none_rating():
    # Unknown vehicle (e.g. APP-006): no rating to look up.
    enrichment = _enrichment(vehicle_rating=None)

    assert enrichment.vehicle_rating is None


@pytest.mark.parametrize(
    ("model", "fields"),
    [entry[1:] for entry in NEGATIVE_COUNTS],
    ids=[entry[0] for entry in NEGATIVE_COUNTS],
)
def test_section_model_negative_count_raises_validation_error(model, fields):
    with pytest.raises(ValidationError):
        model(**fields)


@pytest.mark.parametrize("safety_rating", [0, 6], ids=["rating_0", "rating_6"])
def test_vehicle_rating_safety_rating_outside_1_to_5_raises_validation_error(safety_rating):
    with pytest.raises(ValidationError):
        VehicleRating(safety_rating=safety_rating, theft_risk="low")


def test_vehicle_rating_unknown_theft_risk_raises_validation_error():
    with pytest.raises(ValidationError):
        VehicleRating(safety_rating=5, theft_risk="extreme")


@pytest.mark.parametrize("credit_tier", CREDIT_TIERS, ids=CREDIT_TIERS)
def test_risk_assessment_known_credit_tier_keeps_tier(credit_tier):
    risk = RiskAssessment(**{**VALID_RISK_FIELDS, "credit_tier": credit_tier})

    assert risk.credit_tier == credit_tier


@pytest.mark.parametrize(
    ("field_name", "value"),
    [entry[1:] for entry in OUT_OF_RANGE_RISK_VALUES],
    ids=[entry[0] for entry in OUT_OF_RANGE_RISK_VALUES],
)
def test_risk_assessment_value_outside_0_to_1_raises_validation_error(field_name, value):
    fields = {**VALID_RISK_FIELDS, field_name: value}

    with pytest.raises(ValidationError):
        RiskAssessment(**fields)


def test_decision_unknown_value_raises_validation_error():
    with pytest.raises(ValidationError):
        Decision(decision="MAYBE", rationale="Not a valid decision.")


@pytest.mark.parametrize(
    "coverage_requested", NORMALIZED_COVERAGE, ids=[str(value) for value in NORMALIZED_COVERAGE]
)
def test_applicant_normalized_coverage_keeps_value(coverage_requested):
    applicant = Applicant(coverage_requested=coverage_requested)

    assert applicant.coverage_requested == coverage_requested


@pytest.mark.parametrize("coverage_requested", UNNORMALIZED_COVERAGE, ids=UNNORMALIZED_COVERAGE)
def test_applicant_unnormalized_coverage_raises_validation_error(coverage_requested):
    with pytest.raises(ValidationError):
        Applicant(coverage_requested=coverage_requested)


# ---------- CaseRecord: new record ----------


@pytest.mark.parametrize(
    ("field_name", "expected"),
    NEW_RECORD_INITIAL_VALUES,
    ids=[field_name for field_name, _ in NEW_RECORD_INITIAL_VALUES],
)
def test_case_record_new_record_has_initial_value(field_name, expected):
    record = _new_record()

    assert getattr(record, field_name) == expected


def test_case_record_new_record_has_non_empty_trace_id():
    record = _new_record()

    assert len(record.trace_id) > 0


# ---------- CaseRecord: section ownership ----------


@pytest.mark.parametrize(
    ("agent_name", "section_name", "factory"),
    OWNED_SECTIONS,
    ids=[section_name for _, section_name, _ in OWNED_SECTIONS],
)
def test_case_record_owner_writes_own_section_stores_value(agent_name, section_name, factory):
    record = _new_record()
    value = factory()

    record.write_section(agent_name, section_name, value)

    assert getattr(record, section_name) == value


@pytest.mark.parametrize(
    ("agent_name", "section_name", "factory"), FOREIGN_WRITES, ids=FOREIGN_WRITE_IDS
)
def test_case_record_agent_writes_other_section_raises_ownership_error(
    agent_name, section_name, factory
):
    record = _new_record()

    with pytest.raises(SectionOwnershipError):
        record.write_section(agent_name, section_name, factory())


@pytest.mark.parametrize(
    ("agent_name", "section_name", "factory"), FOREIGN_WRITES, ids=FOREIGN_WRITE_IDS
)
def test_case_record_agent_writes_other_section_leaves_record_unchanged(
    agent_name, section_name, factory
):
    record = _new_record()
    record_before = record.model_copy(deep=True)

    with suppress(SectionOwnershipError):
        record.write_section(agent_name, section_name, factory())

    assert record == record_before


def test_case_record_owner_writes_wrong_type_raises_validation_error():
    record = _new_record()

    with pytest.raises(ValidationError):
        record.write_section("intake_agent", "applicant", _enrichment())


# ---------- CaseRecord: escalation ----------


def test_case_record_escalate_sets_status_needs_human_review():
    record = _new_record("APP-004")

    record.escalate("credit bureau timed out after 3 attempts")

    assert record.status == CaseStatus.NEEDS_HUMAN_REVIEW


def test_case_record_escalate_records_reason():
    record = _new_record("APP-004")

    record.escalate("credit bureau timed out after 3 attempts")

    assert record.escalation_reason == "credit bureau timed out after 3 attempts"


# ---------- CaseStore ----------


def test_case_store_save_returns_path_named_by_case_id(tmp_path):
    store = CaseStore(tmp_path)
    record = _completed_record()

    saved_path = store.save(record)

    assert saved_path == tmp_path / "APP-001.json"


def test_case_store_save_writes_file(tmp_path):
    store = CaseStore(tmp_path)
    record = _completed_record()

    saved_path = store.save(record)

    assert saved_path.exists()


def test_case_store_save_then_load_returns_equal_record(tmp_path):
    store = CaseStore(tmp_path)
    record = _completed_record()
    store.save(record)

    loaded = store.load("APP-001")

    assert loaded == record
