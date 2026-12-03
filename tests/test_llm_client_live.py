"""Live tests: one tiny real call per model deployment. Run locally with `pytest -m live -v -rs`.

Each deployment is called once per module; every check below reuses that response.
"""

from functools import cache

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

AGENT_NAMES = ["intake_agent", "risk_scoring_agent"]
TOKEN_COUNTS = ["tokens_in", "tokens_out"]


class Echo(BaseModel):
    word: str


@pytest.fixture(scope="module")
def real_ping(skip_without_env):
    skip_without_env(REQUIRED_ENV_VARS)
    llm = LLMClient()

    @cache
    def _run(agent_name: str):
        return llm.complete(
            agent_name=agent_name,
            system_prompt='Reply with JSON only, in the form {"word": "<word>"}.',
            user_prompt="Return the word ping.",
            response_model=Echo,
        )

    return _run


# ---------- LLMClient: real deployments ----------


@pytest.mark.parametrize("agent_name", AGENT_NAMES, ids=AGENT_NAMES)
def test_real_llm_client_ping_returns_word_ping(real_ping, agent_name):
    response = real_ping(agent_name)

    assert response.parsed.word.strip().lower() == "ping"


@pytest.mark.parametrize("token_count", TOKEN_COUNTS, ids=TOKEN_COUNTS)
@pytest.mark.parametrize("agent_name", AGENT_NAMES, ids=AGENT_NAMES)
def test_real_llm_client_ping_reports_positive_token_count(real_ping, agent_name, token_count):
    response = real_ping(agent_name)

    assert getattr(response.usage, token_count) > 0


@pytest.mark.parametrize("agent_name", AGENT_NAMES, ids=AGENT_NAMES)
def test_real_llm_client_ping_tokens_used_is_sum_of_in_and_out(real_ping, agent_name):
    response = real_ping(agent_name)

    assert response.usage.tokens_used == response.usage.tokens_in + response.usage.tokens_out
