"""Live tests: one tiny real call per model deployment. Run locally with `pytest -m live`."""

import os

import pytest
from pydantic import BaseModel

from underwriting_pipeline.llm_client import LLMClient

pytestmark = pytest.mark.live

REQUIRED_ENV_VARS = [
    "ANTHROPIC_FOUNDRY_API_KEY",
    "ANTHROPIC_FOUNDRY_BASE_URL",
    "UNDERWRITING_MODEL_INTAKE",
    "UNDERWRITING_MODEL_RISK_SCORING",
]


class Echo(BaseModel):
    word: str


@pytest.fixture(scope="module")
def llm():
    missing = [name for name in REQUIRED_ENV_VARS if not os.environ.get(name)]
    if missing:
        pytest.skip(
            "Live test needs env vars: "
            + ", ".join(missing)
            + " (run: set -a; source .env; set +a)"
        )
    return LLMClient()


@pytest.mark.parametrize("agent_name", ["intake_agent", "risk_scoring_agent"])
def test_real_call_returns_parsed_response_and_token_counts(llm, agent_name):
    response = llm.complete(
        agent_name=agent_name,
        system_prompt='Reply with JSON only, in the form {"word": "<word>"}.',
        user_prompt="Return the word ping.",
        response_model=Echo,
    )

    assert isinstance(response.parsed, Echo)
    assert response.parsed.word.strip().lower() == "ping"
    assert response.usage.tokens_in > 0
    assert response.usage.tokens_out > 0
    assert response.usage.tokens_used == response.usage.tokens_in + response.usage.tokens_out
