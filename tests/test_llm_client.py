"""Unit tests for the LLM adapter: FakeLLMClient, JSON parsing and model-per-agent configuration."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import BaseModel

from underwriting_pipeline.llm_client import (
    LLMCall,
    LLMConfigError,
    LLMResponseError,
    Usage,
    model_for_agent,
    parse_json_response,
)

MODEL_ENV_VARS = {
    "intake_agent": "UNDERWRITING_MODEL_INTAKE",
    "enrichment_agent": "UNDERWRITING_MODEL_ENRICHMENT",
    "risk_scoring_agent": "UNDERWRITING_MODEL_RISK_SCORING",
    "recommendation_agent": "UNDERWRITING_MODEL_RECOMMENDATION",
}

CONFIGURED_USAGE = Usage(tokens_in=100, tokens_out=20)
EXPECTED_USAGE_COUNTS = [("tokens_in", 100), ("tokens_out", 20), ("tokens_used", 120)]

SYSTEM_PROMPT = "You normalize applications."
USER_PROMPT = "Normalize this."

INVALID_JSON_TEXTS = {
    "not_json": "not json at all",
    "unclosed_brace": '{"message": "missing closing brace"',
    "wrong_schema": '{"message": "wrong schema"}',
}

SOURCE_DIRECTORY = Path(__file__).resolve().parents[1] / "src"


class Greeting(BaseModel):
    message: str
    count: int


CANNED_GREETING = Greeting(message="hello", count=2)


def _complete(llm):
    return llm.complete(
        agent_name="intake_agent",
        system_prompt=SYSTEM_PROMPT,
        user_prompt=USER_PROMPT,
        response_model=Greeting,
    )


def _environment_without_foundry_vars() -> dict[str, str]:
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("ANTHROPIC_", "UNDERWRITING_"))
    }
    environment["PYTHONPATH"] = str(SOURCE_DIRECTORY)
    return environment


# ---------- Usage ----------


def test_usage_tokens_used_is_sum_of_in_and_out():
    usage = Usage(tokens_in=120, tokens_out=30)

    assert usage.tokens_used == 150


# ---------- FakeLLMClient ----------


def test_fake_llm_client_canned_model_returns_it_as_parsed(fake_llm):
    llm = fake_llm({"intake_agent": CANNED_GREETING})

    response = _complete(llm)

    assert response.parsed == CANNED_GREETING


@pytest.mark.parametrize(
    ("attribute", "expected"),
    EXPECTED_USAGE_COUNTS,
    ids=[attribute for attribute, _ in EXPECTED_USAGE_COUNTS],
)
def test_fake_llm_client_configured_usage_returns_token_count(fake_llm, attribute, expected):
    llm = fake_llm({"intake_agent": CANNED_GREETING}, usage=CONFIGURED_USAGE)

    response = _complete(llm)

    assert getattr(response.usage, attribute) == expected


def test_fake_llm_client_default_model_returns_fake_model_name(fake_llm):
    llm = fake_llm({"intake_agent": CANNED_GREETING})

    response = _complete(llm)

    assert response.model == "fake-model"


def test_fake_llm_client_one_completion_records_one_call(fake_llm):
    llm = fake_llm({"intake_agent": CANNED_GREETING})

    _complete(llm)

    assert llm.calls == [
        LLMCall(
            agent_name="intake_agent",
            system_prompt=SYSTEM_PROMPT,
            user_prompt=USER_PROMPT,
            response_model=Greeting,
        )
    ]


def test_fake_llm_client_canned_json_text_returns_parsed_model(fake_llm):
    llm = fake_llm({"intake_agent": '{"message": "hi", "count": 1}'})

    response = _complete(llm)

    assert response.parsed == Greeting(message="hi", count=1)


def test_fake_llm_client_invalid_canned_json_raises_response_error(fake_llm):
    llm = fake_llm({"intake_agent": "not json"})

    with pytest.raises(LLMResponseError):
        _complete(llm)


# ---------- parse_json_response ----------


def test_parse_json_response_json_inside_fences_returns_parsed_model():
    text = 'Here you go:\n```json\n{"message": "fenced", "count": 3}\n```\n'

    parsed = parse_json_response(text, Greeting)

    assert parsed == Greeting(message="fenced", count=3)


@pytest.mark.parametrize("text", INVALID_JSON_TEXTS.values(), ids=INVALID_JSON_TEXTS.keys())
def test_parse_json_response_invalid_json_raises_response_error(text):
    with pytest.raises(LLMResponseError):
        parse_json_response(text, Greeting)


# ---------- model_for_agent ----------


@pytest.mark.parametrize(
    ("agent_name", "env_var"), MODEL_ENV_VARS.items(), ids=list(MODEL_ENV_VARS)
)
def test_model_for_agent_env_var_set_returns_deployment_name(monkeypatch, agent_name, env_var):
    monkeypatch.setenv(env_var, f"deployment-for-{agent_name}")

    model = model_for_agent(agent_name)

    assert model == f"deployment-for-{agent_name}"


def test_model_for_agent_env_var_missing_raises_config_error(monkeypatch):
    monkeypatch.delenv("UNDERWRITING_MODEL_INTAKE", raising=False)

    with pytest.raises(LLMConfigError):
        model_for_agent("intake_agent")


def test_model_for_agent_unknown_agent_raises_config_error():
    with pytest.raises(LLMConfigError):
        model_for_agent("pricing_agent")


# ---------- module import ----------


def test_llm_client_import_without_env_vars_succeeds():
    environment = _environment_without_foundry_vars()

    result = subprocess.run(
        [sys.executable, "-c", "import underwriting_pipeline.llm_client"],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
