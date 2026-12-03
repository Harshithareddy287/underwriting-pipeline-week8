"""Live test: the real fallback deployment answers when the primary fails.

Run locally with `pytest -m live -v -rs`. The primary is a fake that always times out, so the
only real call goes to UNDERWRITING_MODEL_FALLBACK.
"""

import anthropic
import httpx2
import pytest
from pydantic import BaseModel

from underwriting_pipeline.llm_client import LLMClient
from underwriting_pipeline.model_fallback import FallbackLLM, fallback_model_name

pytestmark = pytest.mark.live

REQUIRED_ENV_VARS = [
    "ANTHROPIC_FOUNDRY_API_KEY",
    "ANTHROPIC_FOUNDRY_BASE_URL",
    "UNDERWRITING_MODEL_FALLBACK",
]


class Echo(BaseModel):
    word: str


class _TimingOutPrimary:
    def complete(self, **_):
        request = httpx2.Request("POST", "https://example.invalid/anthropic/v1/messages")
        raise anthropic.APITimeoutError(request=request)


# ---------- FallbackLLM: real fallback deployment ----------


def test_real_fallback_model_answers_when_primary_fails(skip_without_env):
    skip_without_env(REQUIRED_ENV_VARS)
    llm = FallbackLLM(_TimingOutPrimary(), LLMClient(model=fallback_model_name()))

    response = llm.complete(
        agent_name="intake_agent",
        system_prompt='Reply with JSON only, in the form {"word": "<word>"}.',
        user_prompt="Return the word ping.",
        response_model=Echo,
    )

    assert response.parsed.word.strip().lower() == "ping"
