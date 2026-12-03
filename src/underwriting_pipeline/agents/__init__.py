"""Pipeline agents. Each is a standalone function that returns its own CaseRecord section."""

from underwriting_pipeline.agents.enrichment_agent import enrichment_agent
from underwriting_pipeline.agents.intake_agent import intake_agent
from underwriting_pipeline.agents.recommendation_agent import recommendation_agent
from underwriting_pipeline.agents.risk_scoring_agent import risk_scoring_agent

__all__ = ["enrichment_agent", "intake_agent", "recommendation_agent", "risk_scoring_agent"]
