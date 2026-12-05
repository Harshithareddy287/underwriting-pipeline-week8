"""Model fallback: retry a failed LLM call once on a second model.

``FallbackLLM`` wraps two LLMs behind the ``LLM`` protocol (adapter/decorator pattern). It falls
back only on temporary errors (timeout, 529 overloaded, invalid reply), never on authentication
or configuration errors. The fallback is ``OpenAIClient`` (openai_client.py): the deployment
from UNDERWRITING_MODEL_FALLBACK (gpt-6-sol) via the ``openai`` SDK, with AZURE_OPENAI_BASE_URL
and AZURE_OPENAI_API_KEY. The orchestrator builds it; retry and escalation live in
failure_handling (branch 10).
"""

import os

import anthropic
from pydantic import BaseModel

from underwriting_pipeline.llm_client import LLM, LLMConfigError, LLMResponse, LLMResponseError

FALLBACK_MODEL_ENV_VAR = "UNDERWRITING_MODEL_FALLBACK"

TEMPORARY_ERRORS: tuple[type[Exception], ...] = (
    anthropic.APITimeoutError,
    anthropic.OverloadedError,
    LLMResponseError,
)


def fallback_model_name() -> str:
    """Return the fallback deployment name from UNDERWRITING_MODEL_FALLBACK."""
    model = os.environ.get(FALLBACK_MODEL_ENV_VAR, "").strip()
    if not model:
        raise LLMConfigError(f"Env var {FALLBACK_MODEL_ENV_VAR} is not set (fallback model)")
    return model


class FallbackLLM:
    """LLM that calls ``primary`` once and, on a temporary error, ``fallback`` with the same call.

    If the fallback also fails, its error is raised chained from the primary's error. Any other
    error from the primary (e.g. authentication) is raised unchanged and the fallback is not called.
    """

    def __init__(self, primary: LLM, fallback: LLM) -> None:
        self.primary = primary
        self.fallback = fallback

    def complete[ParsedModel: BaseModel](
        self,
        *,
        agent_name: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type[ParsedModel],
    ) -> LLMResponse[ParsedModel]:
        call = {
            "agent_name": agent_name,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "response_model": response_model,
        }
        try:
            return self.primary.complete(**call)
        except TEMPORARY_ERRORS as primary_error:
            try:
                return self.fallback.complete(**call)
            except Exception as fallback_error:
                raise fallback_error from primary_error
