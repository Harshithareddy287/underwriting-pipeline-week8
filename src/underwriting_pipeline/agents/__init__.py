"""Pipeline agents. Each is a standalone function that returns its own CaseRecord section."""

from underwriting_pipeline.agents.enrichment_agent import enrichment_agent
from underwriting_pipeline.agents.intake_agent import intake_agent

__all__ = ["enrichment_agent", "intake_agent"]
