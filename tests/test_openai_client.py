"""Unit tests for OpenAIClient, the gpt-6-sol fallback adapter (fake OpenAI SDK, no real API)."""

from types import SimpleNamespace

import httpx2
import openai
import pytest
from pydantic import BaseModel

from underwriting_pipeline import openai_client
from underwriting_pipeline.llm_client import LLMConfigError, LLMResponseError, Usage
from underwriting_pipeline.openai_client import OpenAIClient

MODEL = "gpt-6-sol"
# The model name the API reports can carry a version suffix; it must be copied from the reply.
REPLY_MODEL = "gpt-6-sol-2026-11-01"
BASE_URL = "https://example.invalid/openai/v1"
API_KEY = "test-key"
SYSTEM_PROMPT = "Reply with JSON."
USER_PROMPT = "Return the word ping."

MISSING_ENV_VARS = ["AZURE_OPENAI_BASE_URL", "AZURE_OPENAI_API_KEY"]


class Echo(BaseModel):
    word: str


class _FakeOpenAISdk:
    """Stands in for the ``openai.OpenAI`` class: calling it records the client settings and
    returns a client whose ``responses.create`` records its arguments and returns a fixed reply
    (or raises ``error``)."""

    def __init__(self) -> None:
        self.client_settings: list[dict] = []
        self.created: list[dict] = []
        self.reply_text = '{"word": "ping"}'
        self.error: Exception | None = None

    def __call__(self, **settings):
        self.client_settings.append(settings)
        return SimpleNamespace(responses=SimpleNamespace(create=self._create))

    def _create(self, **arguments):
        self.created.append(arguments)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(
            output_text=self.reply_text,
            usage=SimpleNamespace(input_tokens=12, output_tokens=7),
            model=REPLY_MODEL,
        )


@pytest.fixture
def fake_openai(monkeypatch):
    # OpenAIClient builds its SDK client internally, so it is replaced here (no injection point).
    sdk = _FakeOpenAISdk()
    monkeypatch.setattr(openai_client, "OpenAI", sdk)
    monkeypatch.setenv("AZURE_OPENAI_BASE_URL", BASE_URL)
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", API_KEY)
    monkeypatch.setenv("UNDERWRITING_LLM_TIMEOUT_SECONDS", "30")
    return sdk


def _complete(client: OpenAIClient):
    return client.complete(
        agent_name="intake_agent",
        system_prompt=SYSTEM_PROMPT,
        user_prompt=USER_PROMPT,
        response_model=Echo,
    )


def _timeout_error() -> openai.APITimeoutError:
    request = httpx2.Request("POST", f"{BASE_URL}/responses")
    return openai.APITimeoutError(request=request)


# ---------- OpenAIClient: SDK client ----------


def test_openai_client_new_client_does_not_build_sdk_client(fake_openai):
    OpenAIClient(model=MODEL)

    assert fake_openai.client_settings == []


def test_openai_client_builds_sdk_client_from_env_without_sdk_retries(fake_openai):
    _complete(OpenAIClient(model=MODEL))

    settings = fake_openai.client_settings[0]
    checked = ["base_url", "api_key", "max_retries", "timeout"]
    assert {name: settings[name] for name in checked} == {
        "base_url": BASE_URL,
        "api_key": API_KEY,
        "max_retries": 0,
        "timeout": 30.0,
    }


def test_openai_client_two_calls_build_one_sdk_client(fake_openai):
    client = OpenAIClient(model=MODEL)

    _complete(client)
    _complete(client)

    assert len(fake_openai.client_settings) == 1


@pytest.mark.parametrize("missing_env_var", MISSING_ENV_VARS, ids=MISSING_ENV_VARS)
def test_openai_client_missing_env_var_raises_config_error(
    fake_openai, monkeypatch, missing_env_var
):
    monkeypatch.delenv(missing_env_var)

    with pytest.raises(LLMConfigError):
        _complete(OpenAIClient(model=MODEL))


# ---------- OpenAIClient: request ----------


def test_openai_client_sends_model_prompts_and_low_reasoning_effort(fake_openai):
    _complete(OpenAIClient(model=MODEL))

    arguments = fake_openai.created[0]
    checked = ["model", "instructions", "input", "reasoning"]
    assert {name: arguments[name] for name in checked} == {
        "model": MODEL,
        "instructions": SYSTEM_PROMPT,
        "input": USER_PROMPT,
        "reasoning": {"effort": "low"},
    }


# ---------- OpenAIClient: response ----------


def test_openai_client_reply_parsed_into_response_model(fake_openai):
    response = _complete(OpenAIClient(model=MODEL))

    assert response.parsed == Echo(word="ping")


def test_openai_client_reply_usage_mapped_to_tokens_in_and_out(fake_openai):
    response = _complete(OpenAIClient(model=MODEL))

    assert response.usage == Usage(tokens_in=12, tokens_out=7)


def test_openai_client_reply_model_comes_from_response(fake_openai):
    response = _complete(OpenAIClient(model=MODEL))

    assert response.model == REPLY_MODEL


def test_openai_client_invalid_json_reply_raises_response_error(fake_openai):
    fake_openai.reply_text = "not json"

    with pytest.raises(LLMResponseError):
        _complete(OpenAIClient(model=MODEL))


# ---------- OpenAIClient: SDK errors ----------


def test_openai_client_sdk_timeout_propagates_unchanged(fake_openai):
    fake_openai.error = _timeout_error()

    with pytest.raises(openai.APITimeoutError):
        _complete(OpenAIClient(model=MODEL))
