"""Recommendation agent: the final APPROVE / DENY / REFER decision with a rationale.

Guardrails in code (DESIGN.md §5):
- REFER without calling the LLM when the case is escalated (NEEDS_HUMAN_REVIEW), there is no
  applicant (intake gave up), fields are missing, enrichment or risk is missing, or the risk
  confidence is below 0.5. The rationale names the reason.
- Otherwise the LLM proposes the decision and rationale, and code checks it against the score
  bands (< 0.35 APPROVE, 0.35-0.70 REFER, > 0.70 DENY). On conflict the result is REFER, with
  the conflict noted.
"""

import json

from pydantic import BaseModel

from underwriting_pipeline.case_record import (
    Applicant,
    CaseStatus,
    Decision,
    DecisionValue,
    Enrichment,
    RiskAssessment,
)
from underwriting_pipeline.llm_client import LLM, LLMClient

AGENT_NAME = "recommendation_agent"
APPROVE_BELOW = 0.35
DENY_ABOVE = 0.70
MINIMUM_CONFIDENCE = 0.5


class RecommendationResult(BaseModel):
    """The LLM's reply. Extra fields are ignored."""

    decision: DecisionValue
    rationale: str


RECOMMENDATION_SYSTEM_PROMPT = """\
You are a personal auto insurance underwriter. Decide APPROVE, DENY or REFER (refer to a human
underwriter) for one application.

Use the risk score bands:
- risk_score below 0.35: APPROVE
- risk_score from 0.35 to 0.70: REFER
- risk_score above 0.70: DENY

Base the decision on the risk score, the credit tier, the risk factors and the risk flags.
Give a short rationale (one or two sentences) naming the main factors.

Reply with only a JSON object of the form
{"decision": "APPROVE" | "DENY" | "REFER", "rationale": "<short rationale>"}.
"""


def band_decision(risk_score: float) -> DecisionValue:
    """The decision the score band requires: < 0.35 APPROVE, 0.35-0.70 REFER, > 0.70 DENY."""
    if risk_score < APPROVE_BELOW:
        return "APPROVE"
    if risk_score > DENY_ABOVE:
        return "DENY"
    return "REFER"


def _refer_reason(
    applicant: Applicant | None,
    enrichment: Enrichment | None,
    risk: RiskAssessment | None,
    status: CaseStatus,
) -> str | None:
    """Why the case must be referred without the LLM, or None if the LLM may decide."""
    if status == CaseStatus.NEEDS_HUMAN_REVIEW:
        return "The case was escalated for human review."
    if applicant is None:
        return "No applicant (intake) is available for this case."
    if applicant.missing_fields:
        return f"The application has missing fields: {', '.join(applicant.missing_fields)}."
    if enrichment is None:
        return "No enrichment (external records) is available for this case."
    if risk is None:
        return "No risk assessment is available for this case."
    if risk.confidence < MINIMUM_CONFIDENCE:
        return (
            f"The risk assessment confidence ({risk.confidence}) is below "
            f"{MINIMUM_CONFIDENCE}, so the score is not reliable."
        )
    return None


def recommendation_agent(
    applicant: Applicant | None,
    enrichment: Enrichment | None,
    risk: RiskAssessment | None,
    status: CaseStatus,
    llm: LLM | None = None,
) -> Decision:
    """Return the final Decision for the case.

    Returns REFER without calling the LLM when a guardrail case applies (see module docstring).
    Otherwise makes one LLM call and keeps its decision only if it matches the score band;
    a conflict gives REFER. ``llm=None`` creates a real LLMClient. LLM errors propagate
    unchanged. The inputs are not changed.
    """
    reason = _refer_reason(applicant, enrichment, risk, status)
    if reason is not None:
        return Decision(decision="REFER", rationale=reason)

    case_facts = {
        "risk_score": risk.risk_score,
        "credit_tier": risk.credit_tier,
        "risk_factors": risk.risk_factors,
        "risk_flags": enrichment.risk_flags,
    }
    llm = llm if llm is not None else LLMClient()
    response = llm.complete(
        agent_name=AGENT_NAME,
        system_prompt=RECOMMENDATION_SYSTEM_PROMPT,
        user_prompt=json.dumps(case_facts, indent=2),
        response_model=RecommendationResult,
    )
    result = response.parsed

    expected = band_decision(risk.risk_score)
    if result.decision != expected:
        return Decision(
            decision="REFER",
            rationale=(
                f"Referred: conflict between the LLM decision {result.decision} and the "
                f"score band for risk score {risk.risk_score} (expected {expected})."
            ),
        )
    return Decision(decision=result.decision, rationale=result.rationale)
