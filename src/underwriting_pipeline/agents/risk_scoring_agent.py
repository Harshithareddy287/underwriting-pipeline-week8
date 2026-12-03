"""Risk scoring agent: credit check plus an LLM risk score on a 0.0-1.0 scale.

Code gets the credit tier from the CreditBureau (once, before the LLM). The LLM scores the case
from the applicant, the enrichment risk flags and that tier. Guardrail: the credit tier in the
result always comes from the bureau, never from the LLM.
"""

import json

from pydantic import BaseModel, Field

from underwriting_pipeline.case_record import Applicant, Enrichment, RiskAssessment
from underwriting_pipeline.credit_bureau import CreditBureau, MockCreditBureau
from underwriting_pipeline.llm_client import LLM, LLMClient

AGENT_NAME = "risk_scoring_agent"


class RiskScoreResult(BaseModel):
    """The LLM's reply. Extra fields (such as a credit tier) are ignored."""

    risk_score: float = Field(ge=0.0, le=1.0)
    risk_factors: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


RISK_SCORING_SYSTEM_PROMPT = """\
You score the risk of a personal auto insurance applicant on a 0.0-1.0 scale, using the
applicant's details, the risk flags from their driving, claims and vehicle records, and their
credit tier.

Score bands:
- below 0.35: low risk
- 0.35 to 0.70: medium risk
- above 0.70: high risk

Guidance:
- Strong high-risk signals: dui, multiple_at_fault_accidents, frequent_claims, high_claims_paid,
  poor credit. When several are present, the score is usually above 0.70.
- Moderate signals: moving_violation, a single at_fault_accident, fewer than 3 years licensed,
  high annual mileage (over 20,000), fair credit, high_theft_vehicle, low_safety_rating. These
  usually put the score in the medium band (0.35 to 0.70).
- A clean record, excellent or good credit and an experienced driver: low risk (below 0.35).

List the main factors behind the score in risk_factors (short phrases).
confidence (0.0-1.0) reflects how clear-cut the case is.

Reply with only a JSON object of the form
{"risk_score": <0.0-1.0>, "risk_factors": ["<factor>", ...], "confidence": <0.0-1.0>}.
"""


def risk_scoring_agent(
    applicant: Applicant,
    enrichment: Enrichment,
    llm: LLM | None = None,
    credit_bureau: CreditBureau | None = None,
) -> RiskAssessment:
    """Return the applicant's RiskAssessment: bureau credit tier plus the LLM's score.

    ``llm=None`` creates a real LLMClient; ``credit_bureau=None`` uses MockCreditBureau. Raises
    ValueError if the applicant has no license number, before any credit or LLM call. Errors
    from the bureau (e.g. CreditBureauTimeoutError) and the LLM propagate unchanged; a bureau
    failure means the LLM is not called. The inputs are not changed.
    """
    if applicant.license_number is None:
        raise ValueError("risk_scoring_agent needs applicant.license_number; it is None")

    credit_bureau = credit_bureau if credit_bureau is not None else MockCreditBureau()
    credit_report = credit_bureau.get_credit_report(applicant.license_number)

    case_facts = {
        "applicant": applicant.model_dump(mode="json"),
        "risk_flags": enrichment.risk_flags,
        "credit_tier": credit_report.credit_tier,
    }
    llm = llm if llm is not None else LLMClient()
    response = llm.complete(
        agent_name=AGENT_NAME,
        system_prompt=RISK_SCORING_SYSTEM_PROMPT,
        user_prompt=json.dumps(case_facts, indent=2),
        response_model=RiskScoreResult,
    )
    result = response.parsed

    return RiskAssessment(
        credit_tier=credit_report.credit_tier,
        risk_score=result.risk_score,
        risk_factors=list(result.risk_factors),
        confidence=result.confidence,
    )
