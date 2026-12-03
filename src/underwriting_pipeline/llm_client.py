"""LLM adapter over the Microsoft Foundry SDK (``anthropic.AnthropicFoundry``).

Agents depend only on the ``LLM`` protocol. ``LLMClient`` calls Claude on Foundry;
``FakeLLMClient`` returns canned responses for tests and CI. Configuration is read from env
vars when first needed, so importing this module needs no env vars.
"""

import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol

from anthropic import AnthropicError, AnthropicFoundry
from pydantic import BaseModel, Field, ValidationError, computed_field

AGENT_MODEL_ENV_VARS: dict[str, str] = {
    "intake_agent": "UNDERWRITING_MODEL_INTAKE",
    "enrichment_agent": "UNDERWRITING_MODEL_ENRICHMENT",
    "risk_scoring_agent": "UNDERWRITING_MODEL_RISK_SCORING",
    "recommendation_agent": "UNDERWRITING_MODEL_RECOMMENDATION",
}
API_KEY_ENV_VAR = "ANTHROPIC_FOUNDRY_API_KEY"
BASE_URL_ENV_VAR = "ANTHROPIC_FOUNDRY_BASE_URL"
TIMEOUT_ENV_VAR = "UNDERWRITING_LLM_TIMEOUT_SECONDS"
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_TOKENS = 16000

FENCED_JSON_PATTERN = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


class LLMError(Exception):
    """Base class for errors raised by this module."""


class LLMConfigError(LLMError):
    """Missing or invalid configuration (permanent: escalate, do not retry)."""


class LLMResponseError(LLMError):
    """The model's reply could not be parsed into the expected model (temporary: retry)."""


class Usage(BaseModel):
    """Token counts for one call. Input and output tokens are priced differently."""

    tokens_in: int = Field(ge=0)
    tokens_out: int = Field(ge=0)

    @computed_field
    @property
    def tokens_used(self) -> int:
        return self.tokens_in + self.tokens_out


@dataclass(frozen=True)
class LLMResponse[ParsedModel: BaseModel]:
    """A parsed reply, its token usage, and the model (deployment) that produced it."""

    parsed: ParsedModel
    usage: Usage
    model: str


@dataclass(frozen=True)
class LLMCall:
    """One recorded call to FakeLLMClient."""

    agent_name: str
    system_prompt: str
    user_prompt: str
    response_model: type[BaseModel]


class LLM(Protocol):
    """The interface agents depend on. LLMClient and FakeLLMClient both satisfy it."""

    def complete[ParsedModel: BaseModel](
        self,
        *,
        agent_name: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type[ParsedModel],
    ) -> LLMResponse[ParsedModel]: ...


def model_for_agent(agent_name: str) -> str:
    """Return the Foundry deployment name for an agent, from its UNDERWRITING_MODEL_* env var."""
    env_var = AGENT_MODEL_ENV_VARS.get(agent_name)
    if env_var is None:
        raise LLMConfigError(f"Unknown agent '{agent_name}'")
    model = os.environ.get(env_var, "").strip()
    if not model:
        raise LLMConfigError(f"Env var {env_var} is not set (model for {agent_name})")
    return model


def parse_json_response[ParsedModel: BaseModel](
    text: str, response_model: type[ParsedModel]
) -> ParsedModel:
    """Parse the model's text into ``response_model``. Accepts JSON inside ```json fences."""
    fenced = FENCED_JSON_PATTERN.search(text)
    candidates = [fenced.group(1).strip()] if fenced else [text.strip()]
    if not fenced:
        first_brace, last_brace = text.find("{"), text.rfind("}")
        if 0 <= first_brace < last_brace:
            candidates.append(text[first_brace : last_brace + 1])

    last_error: Exception | None = None
    for candidate in candidates:
        try:
            return response_model.model_validate(json.loads(candidate))
        except (json.JSONDecodeError, ValidationError) as error:
            last_error = error
    raise LLMResponseError(
        f"Reply is not valid JSON for {response_model.__name__}: {last_error}"
    ) from last_error


def timeout_seconds() -> float:
    raw_value = os.environ.get(TIMEOUT_ENV_VAR, "").strip()
    if not raw_value:
        return DEFAULT_TIMEOUT_SECONDS
    try:
        value = float(raw_value)
    except ValueError as error:
        raise LLMConfigError(f"{TIMEOUT_ENV_VAR} must be a number, got '{raw_value}'") from error
    if value <= 0:
        raise LLMConfigError(f"{TIMEOUT_ENV_VAR} must be greater than 0, got {value}")
    return value


class LLMClient:
    """Calls Claude on Microsoft Foundry. The SDK client is created on first use.

    ``max_retries=0``: retries are done by our own failure handling so each attempt is traced.
    SDK timeout and connection errors propagate unchanged. ``model`` (a deployment name), when
    given, is used for every agent instead of the per-agent UNDERWRITING_MODEL_* env var.
    """

    def __init__(self, model: str | None = None, max_tokens: int = DEFAULT_MAX_TOKENS) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self._foundry_client: AnthropicFoundry | None = None

    def _client(self) -> AnthropicFoundry:
        if self._foundry_client is None:
            api_key = os.environ.get(API_KEY_ENV_VAR, "").strip()
            base_url = os.environ.get(BASE_URL_ENV_VAR, "").strip()
            missing = [
                name
                for name, value in ((API_KEY_ENV_VAR, api_key), (BASE_URL_ENV_VAR, base_url))
                if not value
            ]
            if missing:
                raise LLMConfigError(f"Missing env vars: {', '.join(missing)}")
            try:
                self._foundry_client = AnthropicFoundry(
                    api_key=api_key,
                    base_url=base_url,
                    timeout=timeout_seconds(),
                    max_retries=0,
                )
            except AnthropicError as error:
                raise LLMConfigError(f"Could not create the Foundry client: {error}") from error
        return self._foundry_client

    def complete[ParsedModel: BaseModel](
        self,
        *,
        agent_name: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type[ParsedModel],
    ) -> LLMResponse[ParsedModel]:
        model = self.model if self.model is not None else model_for_agent(agent_name)
        message = self._client().messages.create(
            model=model,
            max_tokens=self.max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        if message.stop_reason == "refusal":
            raise LLMResponseError(f"Model {model} declined the request for {agent_name}")

        # Only text blocks carry the answer; thinking blocks are ignored.
        text = "".join(block.text for block in message.content if block.type == "text")
        parsed = parse_json_response(text, response_model)
        usage = Usage(
            tokens_in=message.usage.input_tokens,
            tokens_out=message.usage.output_tokens,
        )
        return LLMResponse(parsed=parsed, usage=usage, model=model)


@dataclass
class FakeLLMClient:
    """Test double: returns a canned reply per agent and records every call.

    A canned reply is either a model instance (returned as is) or text (parsed like a real
    reply, so invalid JSON raises LLMResponseError).
    """

    responses: Mapping[str, BaseModel | str]
    usage: Usage = field(default_factory=lambda: Usage(tokens_in=0, tokens_out=0))
    model: str = "fake-model"
    calls: list[LLMCall] = field(default_factory=list)

    def complete[ParsedModel: BaseModel](
        self,
        *,
        agent_name: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type[ParsedModel],
    ) -> LLMResponse[ParsedModel]:
        self.calls.append(
            LLMCall(
                agent_name=agent_name,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=response_model,
            )
        )
        if agent_name not in self.responses:
            raise LLMConfigError(f"FakeLLMClient has no canned response for '{agent_name}'")

        canned = self.responses[agent_name]
        if isinstance(canned, str):
            parsed = parse_json_response(canned, response_model)
        elif isinstance(canned, response_model):
            parsed = canned
        else:
            raise LLMResponseError(
                f"Canned response for '{agent_name}' is {type(canned).__name__}, "
                f"expected {response_model.__name__}"
            )
        return LLMResponse(parsed=parsed, usage=self.usage, model=self.model)
