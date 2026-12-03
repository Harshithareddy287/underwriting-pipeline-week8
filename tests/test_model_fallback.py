"""Unit tests for FallbackLLM, fallback_model_name and LLMClient's model override (fakes only)."""

from contextlib import suppress
from types import SimpleNamespace

import anthropic
import httpx2
import pytest
from pydantic import BaseModel

from underwriting_pipeline import llm_client
from underwriting_pipeline.llm_client import (
    FakeLLMClient,
    LLMCall,
    LLMClient,
    LLMConfigError,
    LLMResponseError,
)
from underwriting_pipeline.model_fallback import FallbackLLM, fallback_model_name

FALLBACK_ENV_VAR = "UNDERWRITING_MODEL_FALLBACK"
SYSTEM_PROMPT = "Reply with JSON."
USER_PROMPT = "Return the word ping."


class Echo(BaseModel):
    word: str


CANNED_ECHO = Echo(word="ping")


def _request() -> httpx2.Request:
    return httpx2.Request("POST", "https://example.invalid/anthropic/v1/messages")


def _timeout_error() -> anthropic.APITimeoutError:
    return anthropic.APITimeoutError(request=_request())


def _overloaded_error() -> anthropic.OverloadedError:
    response = httpx2.Response(529, request=_request())
    return anthropic.OverloadedError("overloaded", response=response, body=None)


def _authentication_error() -> anthropic.AuthenticationError:
    response = httpx2.Response(401, request=_request())
    return anthropic.AuthenticationError("invalid api key", response=response, body=None)


TEMPORARY_ERRORS = [
    ("timeout", _timeout_error),
    ("overloaded_529", _overloaded_error),
    ("llm_response_error", lambda: LLMResponseError("reply is not valid JSON")),
]


class _RaisingLLM:
    """LLM fake that raises the given error on every call."""

    def __init__(self, error: Exception) -> None:
        self.error = error

    def complete(self, **_):
        raise self.error


class _ExplodingLLM:
    def complete(self, **_):
        raise AssertionError("fallback LLM must not be called")


def _fake_llm(model: str) -> FakeLLMClient:
    return FakeLLMClient(responses={"intake_agent": CANNED_ECHO}, model=model)


def _complete(llm):
    return llm.complete(
        agent_name="intake_agent",
        system_prompt=SYSTEM_PROMPT,
        user_prompt=USER_PROMPT,
        response_model=Echo,
    )


class _FakeFoundry:
    """Stands in for AnthropicFoundry: records messages.create kwargs, returns a fixed reply."""

    created: list[dict] = []

    def __init__(self, **_) -> None:
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        _FakeFoundry.created.append(kwargs)
        return SimpleNamespace(
            stop_reason="end_turn",
            content=[SimpleNamespace(type="text", text='{"word": "ping"}')],
            usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        )


@pytest.fixture
def fake_foundry(monkeypatch):
    # LLMClient builds its SDK client internally, so it is replaced here (no injection point).
    _FakeFoundry.created = []
    monkeypatch.setattr(llm_client, "AnthropicFoundry", _FakeFoundry)
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://example.invalid/anthropic")
    monkeypatch.delenv("UNDERWRITING_MODEL_INTAKE", raising=False)
    return _FakeFoundry


# ---------- FallbackLLM: primary succeeds ----------


def test_fallback_llm_primary_succeeds_returns_primary_response():
    llm = FallbackLLM(_fake_llm("primary-model"), _fake_llm("fallback-model"))

    response = _complete(llm)

    assert response.model == "primary-model"


def test_fallback_llm_primary_succeeds_does_not_call_fallback():
    llm = FallbackLLM(_fake_llm("primary-model"), _ExplodingLLM())

    # _ExplodingLLM fails the test if the fallback is called
    _complete(llm)


# ---------- FallbackLLM: primary fails ----------


@pytest.mark.parametrize(
    "make_error",
    [make_error for _, make_error in TEMPORARY_ERRORS],
    ids=[case_id for case_id, _ in TEMPORARY_ERRORS],
)
def test_fallback_llm_primary_temporary_error_returns_fallback_response(make_error):
    llm = FallbackLLM(_RaisingLLM(make_error()), _fake_llm("fallback-model"))

    response = _complete(llm)

    assert response.model == "fallback-model"


def test_fallback_llm_primary_authentication_error_raises_it_unchanged():
    llm = FallbackLLM(_RaisingLLM(_authentication_error()), _ExplodingLLM())

    with pytest.raises(anthropic.AuthenticationError, match="invalid api key"):
        _complete(llm)


def test_fallback_llm_primary_authentication_error_does_not_call_fallback():
    llm = FallbackLLM(_RaisingLLM(_authentication_error()), _ExplodingLLM())

    with suppress(anthropic.AuthenticationError):
        # _ExplodingLLM fails the test if the fallback is called
        _complete(llm)


def test_fallback_llm_both_fail_raises_fallback_error():
    llm = FallbackLLM(_RaisingLLM(_timeout_error()), _RaisingLLM(_overloaded_error()))

    with pytest.raises(anthropic.OverloadedError):
        _complete(llm)


def test_fallback_llm_both_fail_chains_fallback_error_from_primary_error():
    primary_error = _timeout_error()
    llm = FallbackLLM(_RaisingLLM(primary_error), _RaisingLLM(_overloaded_error()))

    with pytest.raises(anthropic.OverloadedError) as raised:
        _complete(llm)

    assert raised.value.__cause__ is primary_error


def test_fallback_llm_fallback_receives_same_arguments_as_primary():
    fallback = _fake_llm("fallback-model")
    llm = FallbackLLM(_RaisingLLM(_timeout_error()), fallback)

    _complete(llm)

    assert fallback.calls == [
        LLMCall(
            agent_name="intake_agent",
            system_prompt=SYSTEM_PROMPT,
            user_prompt=USER_PROMPT,
            response_model=Echo,
        )
    ]


# ---------- fallback_model_name ----------


def test_fallback_model_name_env_var_set_returns_deployment_name(monkeypatch):
    monkeypatch.setenv(FALLBACK_ENV_VAR, "claude-sonnet-4-6")

    model = fallback_model_name()

    assert model == "claude-sonnet-4-6"


def test_fallback_model_name_env_var_missing_raises_config_error(monkeypatch):
    monkeypatch.delenv(FALLBACK_ENV_VAR, raising=False)

    with pytest.raises(LLMConfigError):
        fallback_model_name()


# ---------- LLMClient: model override ----------


def test_llm_client_model_given_sends_that_model_instead_of_agent_model(fake_foundry):
    # UNDERWRITING_MODEL_INTAKE is unset, so model_for_agent would raise if it were used.
    client = LLMClient(model="claude-sonnet-4-6")

    _complete(client)

    assert fake_foundry.created[0]["model"] == "claude-sonnet-4-6"
