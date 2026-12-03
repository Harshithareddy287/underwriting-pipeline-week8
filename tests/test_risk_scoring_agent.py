"""Unit tests for risk_scoring_agent (FakeLLMClient and a spy credit bureau, no real API)."""

import json
from contextlib import suppress

import pytest

from underwriting_pipeline.agents.risk_scoring_agent import RiskScoreResult, risk_scoring_agent
from underwriting_pipeline.case_record import (
    Applicant,
    ClaimsHistory,
    DrivingRecord,
    Enrichment,
    VehicleRating,
)
from underwriting_pipeline.credit_bureau import CreditBureauTimeoutError, CreditReport
from underwriting_pipeline.data_sources import SourceRecordNotFoundError
from underwriting_pipeline.llm_client import LLMResponseError

LICENSE_NUMBER = "TX-D1000003"
BUREAU_TIER = "poor"

APPLICANT = Applicant(
    full_name="Robert Hale",
    license_number=LICENSE_NUMBER,
    license_state="TX",
    years_licensed=25,
    vehicle_year=2016,
    vehicle_make="Ford",
    vehicle_model="F-150",
    annual_mileage=15000,
    coverage_requested="liability",
)

RISK_FLAGS = ["dui", "multiple_at_fault_accidents"]

ENRICHMENT = Enrichment(
    driving_record=DrivingRecord(violations=2, at_fault_accidents=2, dui_count=1),
    claims_history=ClaimsHistory(claims_count=3, total_paid=18500),
    vehicle_rating=VehicleRating(safety_rating=4, theft_risk="medium"),
    risk_flags=RISK_FLAGS,
)

LLM_RESULT = {
    "risk_score": 0.82,
    "risk_factors": ["DUI on record", "two at-fault accidents"],
    "confidence": 0.9,
}

PASSED_THROUGH_FIELDS = [
    ("risk_score", pytest.approx(0.82)),
    ("risk_factors", ["DUI on record", "two at-fault accidents"]),
    ("confidence", pytest.approx(0.9)),
]

USER_PROMPT_TEXTS = [
    ("credit_tier", BUREAU_TIER),
    *[(f"flag_{flag}", flag) for flag in RISK_FLAGS],
    ("years_licensed", '"years_licensed": 25'),
    ("annual_mileage", '"annual_mileage": 15000'),
]

SCORE_THRESHOLDS = ["0.35", "0.70"]

OUT_OF_RANGE_SCORES = [("below_0", -0.1), ("above_1", 1.5)]

# APP-003's license in data/mock_credit_bureau.json.
DEFAULT_FILE_TIER = "poor"


class _SpyCreditBureau:
    """Fake credit bureau and spy: returns a fixed tier (or raises) and records every call."""

    def __init__(self, credit_tier: str = BUREAU_TIER, error: Exception | None = None, events=None):
        self.credit_tier = credit_tier
        self.error = error
        self.calls: list[str] = []
        self.events = events if events is not None else []

    def get_credit_report(self, license_number: str) -> CreditReport:
        self.calls.append(license_number)
        self.events.append("credit_bureau")
        if self.error is not None:
            raise self.error
        return CreditReport(credit_tier=self.credit_tier)


class _OrderRecordingLLM:
    """Wraps an LLM and records "llm" in a shared event list when it is called."""

    def __init__(self, llm, events: list[str]) -> None:
        self.llm = llm
        self.events = events

    def complete(self, **kwargs):
        self.events.append("llm")
        return self.llm.complete(**kwargs)


class _ExplodingLLM:
    def complete(self, **_):
        raise AssertionError("LLM must not be called")


class _TimingOutLLM:
    def complete(self, **_):
        raise TimeoutError("foundry request timed out")


def _llm_returning(fake_llm, **overrides):
    return fake_llm({"risk_scoring_agent": json.dumps({**LLM_RESULT, **overrides})})


def _applicant_without_license() -> Applicant:
    return APPLICANT.model_copy(update={"license_number": None})


# ---------- risk_scoring_agent: results ----------


def test_risk_scoring_agent_credit_tier_is_copied_from_credit_bureau(fake_llm):
    bureau = _SpyCreditBureau(credit_tier="fair")

    risk = risk_scoring_agent(
        APPLICANT, ENRICHMENT, llm=_llm_returning(fake_llm), credit_bureau=bureau
    )

    assert risk.credit_tier == "fair"


@pytest.mark.parametrize(
    ("field_name", "expected"),
    PASSED_THROUGH_FIELDS,
    ids=[field_name for field_name, _ in PASSED_THROUGH_FIELDS],
)
def test_risk_scoring_agent_llm_result_field_is_passed_through(fake_llm, field_name, expected):
    risk = risk_scoring_agent(
        APPLICANT, ENRICHMENT, llm=_llm_returning(fake_llm), credit_bureau=_SpyCreditBureau()
    )

    assert getattr(risk, field_name) == expected


def test_risk_scoring_agent_llm_returns_credit_tier_bureau_tier_wins(fake_llm):
    llm = _llm_returning(fake_llm, credit_tier="excellent")

    risk = risk_scoring_agent(APPLICANT, ENRICHMENT, llm=llm, credit_bureau=_SpyCreditBureau())

    assert risk.credit_tier == BUREAU_TIER


def test_risk_scoring_agent_credit_bureau_none_reads_mock_credit_bureau_file(fake_llm):
    risk = risk_scoring_agent(APPLICANT, ENRICHMENT, llm=_llm_returning(fake_llm))

    assert risk.credit_tier == DEFAULT_FILE_TIER


def test_risk_scoring_agent_any_input_leaves_applicant_unchanged(fake_llm):
    applicant = APPLICANT.model_copy(deep=True)

    risk_scoring_agent(
        applicant, ENRICHMENT, llm=_llm_returning(fake_llm), credit_bureau=_SpyCreditBureau()
    )

    assert applicant == APPLICANT


def test_risk_scoring_agent_any_input_leaves_enrichment_unchanged(fake_llm):
    enrichment = ENRICHMENT.model_copy(deep=True)

    risk_scoring_agent(
        APPLICANT, enrichment, llm=_llm_returning(fake_llm), credit_bureau=_SpyCreditBureau()
    )

    assert enrichment == ENRICHMENT


# ---------- risk_scoring_agent: credit bureau wiring ----------


def test_risk_scoring_agent_calls_credit_bureau_once_with_license_number(fake_llm):
    bureau = _SpyCreditBureau()

    risk_scoring_agent(APPLICANT, ENRICHMENT, llm=_llm_returning(fake_llm), credit_bureau=bureau)

    assert bureau.calls == [LICENSE_NUMBER]


def test_risk_scoring_agent_calls_credit_bureau_before_llm(fake_llm):
    events: list[str] = []
    bureau = _SpyCreditBureau(events=events)
    llm = _OrderRecordingLLM(_llm_returning(fake_llm), events)

    risk_scoring_agent(APPLICANT, ENRICHMENT, llm=llm, credit_bureau=bureau)

    assert events == ["credit_bureau", "llm"]


# ---------- risk_scoring_agent: LLM wiring ----------


def test_risk_scoring_agent_one_assessment_makes_one_llm_call(fake_llm):
    llm = _llm_returning(fake_llm)

    risk_scoring_agent(APPLICANT, ENRICHMENT, llm=llm, credit_bureau=_SpyCreditBureau())

    assert len(llm.calls) == 1


def test_risk_scoring_agent_calls_llm_as_risk_scoring_agent(fake_llm):
    llm = _llm_returning(fake_llm)

    risk_scoring_agent(APPLICANT, ENRICHMENT, llm=llm, credit_bureau=_SpyCreditBureau())

    assert llm.calls[0].agent_name == "risk_scoring_agent"


def test_risk_scoring_agent_requests_risk_score_result_response_model(fake_llm):
    llm = _llm_returning(fake_llm)

    risk_scoring_agent(APPLICANT, ENRICHMENT, llm=llm, credit_bureau=_SpyCreditBureau())

    assert llm.calls[0].response_model is RiskScoreResult


@pytest.mark.parametrize(
    "expected_text",
    [text for _, text in USER_PROMPT_TEXTS],
    ids=[case_id for case_id, _ in USER_PROMPT_TEXTS],
)
def test_risk_scoring_agent_user_prompt_contains_case_fact(fake_llm, expected_text):
    llm = _llm_returning(fake_llm)

    risk_scoring_agent(APPLICANT, ENRICHMENT, llm=llm, credit_bureau=_SpyCreditBureau())

    assert expected_text in llm.calls[0].user_prompt


@pytest.mark.parametrize("threshold", SCORE_THRESHOLDS, ids=SCORE_THRESHOLDS)
def test_risk_scoring_agent_system_prompt_states_score_threshold(fake_llm, threshold):
    llm = _llm_returning(fake_llm)

    risk_scoring_agent(APPLICANT, ENRICHMENT, llm=llm, credit_bureau=_SpyCreditBureau())

    assert threshold in llm.calls[0].system_prompt


# ---------- risk_scoring_agent: failures ----------


def test_risk_scoring_agent_license_number_none_raises_value_error():
    applicant = _applicant_without_license()

    with pytest.raises(ValueError, match="license_number"):
        risk_scoring_agent(
            applicant, ENRICHMENT, llm=_ExplodingLLM(), credit_bureau=_SpyCreditBureau()
        )


def test_risk_scoring_agent_license_number_none_calls_neither_bureau_nor_llm():
    applicant = _applicant_without_license()
    bureau = _SpyCreditBureau()

    with suppress(ValueError):
        # _ExplodingLLM fails the test if the LLM is called
        risk_scoring_agent(applicant, ENRICHMENT, llm=_ExplodingLLM(), credit_bureau=bureau)

    assert bureau.calls == []


def test_risk_scoring_agent_credit_bureau_timeout_propagates():
    bureau = _SpyCreditBureau(error=CreditBureauTimeoutError("credit bureau timed out"))

    with pytest.raises(CreditBureauTimeoutError, match="credit bureau timed out"):
        risk_scoring_agent(APPLICANT, ENRICHMENT, llm=_ExplodingLLM(), credit_bureau=bureau)


def test_risk_scoring_agent_credit_bureau_timeout_does_not_call_llm():
    bureau = _SpyCreditBureau(error=CreditBureauTimeoutError("credit bureau timed out"))

    with suppress(CreditBureauTimeoutError):
        # _ExplodingLLM fails the test if the LLM is called
        risk_scoring_agent(APPLICANT, ENRICHMENT, llm=_ExplodingLLM(), credit_bureau=bureau)


def test_risk_scoring_agent_unknown_license_propagates_not_found():
    bureau = _SpyCreditBureau(error=SourceRecordNotFoundError(f"No credit for {LICENSE_NUMBER}"))

    with pytest.raises(SourceRecordNotFoundError, match=LICENSE_NUMBER):
        risk_scoring_agent(APPLICANT, ENRICHMENT, llm=_ExplodingLLM(), credit_bureau=bureau)


@pytest.mark.parametrize(
    "risk_score",
    [score for _, score in OUT_OF_RANGE_SCORES],
    ids=[case_id for case_id, _ in OUT_OF_RANGE_SCORES],
)
def test_risk_scoring_agent_llm_score_outside_0_to_1_raises_response_error(fake_llm, risk_score):
    llm = _llm_returning(fake_llm, risk_score=risk_score)

    with pytest.raises(LLMResponseError):
        risk_scoring_agent(APPLICANT, ENRICHMENT, llm=llm, credit_bureau=_SpyCreditBureau())


def test_risk_scoring_agent_llm_times_out_propagates_timeout_error():
    with pytest.raises(TimeoutError, match="foundry request timed out"):
        risk_scoring_agent(
            APPLICANT, ENRICHMENT, llm=_TimingOutLLM(), credit_bureau=_SpyCreditBureau()
        )
