"""Unit tests for recommendation_agent and RecommendationResult (FakeLLMClient, no real API)."""

import json
from datetime import date

import pytest
from pydantic import ValidationError

from underwriting_pipeline.agents.recommendation_agent import (
    RecommendationResult,
    recommendation_agent,
)
from underwriting_pipeline.case_record import (
    Applicant,
    CaseStatus,
    ClaimsHistory,
    Decision,
    DrivingRecord,
    Enrichment,
    RiskAssessment,
    VehicleRating,
)
from underwriting_pipeline.llm_client import LLMResponseError

APPLICANT = Applicant(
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
)

ENRICHMENT = Enrichment(
    driving_record=DrivingRecord(violations=1, at_fault_accidents=0, dui_count=0),
    claims_history=ClaimsHistory(claims_count=0, total_paid=0),
    vehicle_rating=VehicleRating(safety_rating=5, theft_risk="medium"),
    risk_flags=["moving_violation"],
)

RISK = RiskAssessment(
    credit_tier="good",
    risk_score=0.21,
    risk_factors=["long clean record"],
    confidence=0.9,
)

STATUS = CaseStatus.IN_PROGRESS

LLM_RATIONALE = "Low risk score, good credit and one minor violation."


def _risk(**overrides) -> RiskAssessment:
    return RISK.model_copy(update=overrides)


def _inputs(**overrides) -> dict:
    return {
        "applicant": APPLICANT,
        "enrichment": ENRICHMENT,
        "risk": RISK,
        "status": STATUS,
        **overrides,
    }


# Each case: (id, inputs, word or phrase the rationale must contain, lower case).
REFER_WITHOUT_LLM_CASES = [
    (
        "missing_fields",
        _inputs(
            applicant=APPLICANT.model_copy(
                update={"date_of_birth": None, "missing_fields": ["date_of_birth"]}
            )
        ),
        "date_of_birth",
    ),
    ("applicant_none", _inputs(applicant=None), "applicant"),
    ("enrichment_none", _inputs(enrichment=None), "enrichment"),
    ("risk_none", _inputs(risk=None), "risk assessment"),
    ("needs_human_review", _inputs(status=CaseStatus.NEEDS_HUMAN_REVIEW), "human review"),
    ("low_confidence", _inputs(risk=_risk(confidence=0.49)), "confidence"),
]
REFER_WITHOUT_LLM_IDS = [case_id for case_id, _, _ in REFER_WITHOUT_LLM_CASES]

# The LLM proposes APPROVE or DENY at each band boundary; code keeps it only inside its band.
BAND_CASES = [
    (0.0, "APPROVE", "APPROVE"),
    (0.0, "DENY", "REFER"),
    (0.3499, "APPROVE", "APPROVE"),
    (0.3499, "DENY", "REFER"),
    (0.35, "APPROVE", "REFER"),
    (0.35, "DENY", "REFER"),
    (0.5, "REFER", "REFER"),
    (0.70, "APPROVE", "REFER"),
    (0.70, "DENY", "REFER"),
    (0.7001, "APPROVE", "REFER"),
    (0.7001, "DENY", "DENY"),
    (1.0, "APPROVE", "REFER"),
    (1.0, "DENY", "DENY"),
]
BAND_IDS = [f"score_{score}-llm_{llm_decision}" for score, llm_decision, _ in BAND_CASES]

USER_PROMPT_TEXTS = [
    ("risk_score", "0.21"),
    ("credit_tier", "good"),
    ("risk_factor", "long clean record"),
    ("risk_flag", "moving_violation"),
]


class _ExplodingLLM:
    def complete(self, **_):
        raise AssertionError("LLM must not be called")


class _TimingOutLLM:
    def complete(self, **_):
        raise TimeoutError("foundry request timed out")


def _llm_returning(fake_llm, decision: str, rationale: str = LLM_RATIONALE):
    reply = json.dumps({"decision": decision, "rationale": rationale})
    return fake_llm({"recommendation_agent": reply})


# ---------- recommendation_agent: REFER without the LLM ----------


@pytest.mark.parametrize(
    ("inputs", "reason"),
    [(inputs, reason) for _, inputs, reason in REFER_WITHOUT_LLM_CASES],
    ids=REFER_WITHOUT_LLM_IDS,
)
def test_recommendation_agent_guardrail_case_returns_refer(inputs, reason):
    decision = recommendation_agent(**inputs, llm=_ExplodingLLM())

    assert decision.decision == "REFER"


@pytest.mark.parametrize(
    ("inputs", "reason"),
    [(inputs, reason) for _, inputs, reason in REFER_WITHOUT_LLM_CASES],
    ids=REFER_WITHOUT_LLM_IDS,
)
def test_recommendation_agent_guardrail_case_does_not_call_llm(inputs, reason):
    # _ExplodingLLM fails the test if the LLM is called
    recommendation_agent(**inputs, llm=_ExplodingLLM())


@pytest.mark.parametrize(
    ("inputs", "reason"),
    [(inputs, reason) for _, inputs, reason in REFER_WITHOUT_LLM_CASES],
    ids=REFER_WITHOUT_LLM_IDS,
)
def test_recommendation_agent_guardrail_case_rationale_names_reason(inputs, reason):
    decision = recommendation_agent(**inputs, llm=_ExplodingLLM())

    assert reason in decision.rationale.lower()


def test_recommendation_agent_confidence_exactly_0_5_uses_llm_decision(fake_llm):
    llm = _llm_returning(fake_llm, "APPROVE")

    decision = recommendation_agent(**_inputs(risk=_risk(confidence=0.5)), llm=llm)

    assert decision == Decision(decision="APPROVE", rationale=LLM_RATIONALE)


# ---------- recommendation_agent: score-band guardrail ----------


@pytest.mark.parametrize(("risk_score", "llm_decision", "expected"), BAND_CASES, ids=BAND_IDS)
def test_recommendation_agent_llm_decision_is_checked_against_score_band(
    fake_llm, risk_score, llm_decision, expected
):
    llm = _llm_returning(fake_llm, llm_decision)

    decision = recommendation_agent(**_inputs(risk=_risk(risk_score=risk_score)), llm=llm)

    assert decision.decision == expected


def test_recommendation_agent_llm_matches_band_returns_llm_decision_and_rationale(fake_llm):
    llm = _llm_returning(fake_llm, "APPROVE")

    decision = recommendation_agent(**_inputs(), llm=llm)

    assert decision == Decision(decision="APPROVE", rationale=LLM_RATIONALE)


def test_recommendation_agent_llm_conflicts_with_band_returns_refer(fake_llm):
    llm = _llm_returning(fake_llm, "APPROVE")

    decision = recommendation_agent(**_inputs(risk=_risk(risk_score=0.85)), llm=llm)

    assert decision.decision == "REFER"


def test_recommendation_agent_llm_conflicts_with_band_rationale_mentions_conflict(fake_llm):
    llm = _llm_returning(fake_llm, "APPROVE")

    decision = recommendation_agent(**_inputs(risk=_risk(risk_score=0.85)), llm=llm)

    assert "conflict" in decision.rationale.lower()


# ---------- recommendation_agent: LLM wiring ----------


def test_recommendation_agent_one_case_makes_one_llm_call(fake_llm):
    llm = _llm_returning(fake_llm, "APPROVE")

    recommendation_agent(**_inputs(), llm=llm)

    assert len(llm.calls) == 1


def test_recommendation_agent_calls_llm_as_recommendation_agent(fake_llm):
    llm = _llm_returning(fake_llm, "APPROVE")

    recommendation_agent(**_inputs(), llm=llm)

    assert llm.calls[0].agent_name == "recommendation_agent"


def test_recommendation_agent_requests_recommendation_result_response_model(fake_llm):
    llm = _llm_returning(fake_llm, "APPROVE")

    recommendation_agent(**_inputs(), llm=llm)

    assert llm.calls[0].response_model is RecommendationResult


@pytest.mark.parametrize(
    "expected_text",
    [text for _, text in USER_PROMPT_TEXTS],
    ids=[case_id for case_id, _ in USER_PROMPT_TEXTS],
)
def test_recommendation_agent_user_prompt_contains_case_fact(fake_llm, expected_text):
    llm = _llm_returning(fake_llm, "APPROVE")

    recommendation_agent(**_inputs(), llm=llm)

    assert expected_text in llm.calls[0].user_prompt


# ---------- recommendation_agent: failures and inputs ----------


def test_recommendation_agent_llm_times_out_propagates_timeout_error():
    with pytest.raises(TimeoutError, match="foundry request timed out"):
        recommendation_agent(**_inputs(), llm=_TimingOutLLM())


def test_recommendation_agent_llm_returns_invalid_decision_raises_response_error(fake_llm):
    llm = _llm_returning(fake_llm, "MAYBE")

    with pytest.raises(LLMResponseError):
        recommendation_agent(**_inputs(), llm=llm)


def test_recommendation_agent_any_input_leaves_inputs_unchanged(fake_llm):
    applicant = APPLICANT.model_copy(deep=True)
    enrichment = ENRICHMENT.model_copy(deep=True)
    risk = RISK.model_copy(deep=True)

    recommendation_agent(
        applicant, enrichment, risk, STATUS, llm=_llm_returning(fake_llm, "APPROVE")
    )

    assert (applicant, enrichment, risk) == (APPLICANT, ENRICHMENT, RISK)


# ---------- RecommendationResult ----------


def test_recommendation_result_invalid_decision_raises_validation_error():
    with pytest.raises(ValidationError):
        RecommendationResult(decision="MAYBE", rationale="Not a valid decision.")


def test_recommendation_result_extra_fields_are_ignored():
    reply = {"decision": "DENY", "rationale": "High risk.", "risk_score": 0.9}

    result = RecommendationResult.model_validate(reply)

    assert result == RecommendationResult(decision="DENY", rationale="High risk.")
