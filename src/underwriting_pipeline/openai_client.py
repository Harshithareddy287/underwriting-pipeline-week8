"""LLM adapter over the official ``openai`` SDK, for the fallback model (DESIGN.md §4).

``OpenAIClient`` calls an OpenAI model deployed on the same Azure Foundry resource as the Claude
primaries (``UNDERWRITING_MODEL_FALLBACK``, e.g. gpt-6-sol) through the Responses API, and
satisfies the ``LLM`` protocol, so ``FallbackLLM`` can use it in place of ``LLMClient``.
Configuration is read from env vars when the first call is made, so importing this module and
creating a client need no env vars.
"""

import os

from openai import OpenAI
from pydantic import BaseModel

from underwriting_pipeline.llm_client import (
    LLMConfigError,
    LLMResponse,
    Usage,
    parse_json_response,
    timeout_seconds,
)

BASE_URL_ENV_VAR = "AZURE_OPENAI_BASE_URL"
API_KEY_ENV_VAR = "AZURE_OPENAI_API_KEY"
REASONING_EFFORT = "low"


class OpenAIClient:
    """Calls one OpenAI deployment via the Responses API. The SDK client is created on first use.

    ``max_retries=0``: retries are done by our own failure handling so each attempt is traced.
    The reply text is parsed like ``LLMClient`` (invalid output raises LLMResponseError); SDK
    errors such as timeouts propagate unchanged.
    """

    def __init__(self, model: str) -> None:
        self.model = model
        self._openai_client: OpenAI | None = None

    def _client(self) -> OpenAI:
        if self._openai_client is None:
            base_url = os.environ.get(BASE_URL_ENV_VAR, "").strip()
            api_key = os.environ.get(API_KEY_ENV_VAR, "").strip()
            missing = [
                name
                for name, value in ((BASE_URL_ENV_VAR, base_url), (API_KEY_ENV_VAR, api_key))
                if not value
            ]
            if missing:
                raise LLMConfigError(f"Missing env vars: {', '.join(missing)}")
            self._openai_client = OpenAI(
                base_url=base_url,
                api_key=api_key,
                timeout=timeout_seconds(),
                max_retries=0,
            )
        return self._openai_client

    def complete[ParsedModel: BaseModel](
        self,
        *,
        agent_name: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type[ParsedModel],
    ) -> LLMResponse[ParsedModel]:
        response = self._client().responses.create(
            model=self.model,
            instructions=system_prompt,
            input=user_prompt,
            reasoning={"effort": REASONING_EFFORT},
        )
        parsed = parse_json_response(response.output_text, response_model)
        usage = Usage(
            tokens_in=response.usage.input_tokens,
            tokens_out=response.usage.output_tokens,
        )
        return LLMResponse(parsed=parsed, usage=usage, model=response.model)
