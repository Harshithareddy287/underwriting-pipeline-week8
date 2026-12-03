"""Tests for the LLM adapter: FakeLLMClient, JSON parsing and model-per-agent configuration."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import BaseModel

from underwriting_pipeline.llm_client import (
    FakeLLMClient,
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


class Greeting(BaseModel):
    message: str
    count: int


# --- Usage and FakeLLMClient -----------------------------------------------------------------


def test_usage_tokens_used_is_sum_of_in_and_out():
    usage = Usage(tokens_in=120, tokens_out=30)

    assert usage.tokens_used == 150


def test_fake_llm_client_returns_canned_model_and_records_calls():
    canned = Greeting(message="hello", count=2)
    llm = FakeLLMClient(
        responses={"intake_agent": canned},
        usage=Usage(tokens_in=100, tokens_out=20),
    )

    response = llm.complete(
        agent_name="intake_agent",
        system_prompt="You normalize applications.",
        user_prompt="Normalize this.",
        response_model=Greeting,
    )

    assert response.parsed == canned
    assert response.usage.tokens_in == 100
    assert response.usage.tokens_out == 20
    assert response.usage.tokens_used == 120
    assert isinstance(response.model, str) and response.model

    assert len(llm.calls) == 1
    call = llm.calls[0]
    assert call.agent_name == "intake_agent"
    assert call.system_prompt == "You normalize applications."
    assert call.user_prompt == "Normalize this."


def test_fake_llm_client_parses_canned_json_text():
    llm = FakeLLMClient(responses={"intake_agent": '{"message": "hi", "count": 1}'})

    response = llm.complete(
        agent_name="intake_agent",
        system_prompt="system",
        user_prompt="user",
        response_model=Greeting,
    )

    assert response.parsed == Greeting(message="hi", count=1)


# --- JSON parsing ----------------------------------------------------------------------------


def test_parse_json_response_accepts_json_inside_fences():
    text = 'Here you go:\n```json\n{"message": "fenced", "count": 3}\n```\n'

    assert parse_json_response(text, Greeting) == Greeting(message="fenced", count=3)


@pytest.mark.parametrize(
    "text",
    [
        "not json at all",
        '{"message": "missing closing brace"',
        '{"message": "wrong schema"}',
    ],
)
def test_parse_json_response_rejects_invalid_json(text):
    with pytest.raises(LLMResponseError):
        parse_json_response(text, Greeting)


def test_fake_llm_client_raises_on_invalid_canned_json():
    llm = FakeLLMClient(responses={"intake_agent": "not json"})

    with pytest.raises(LLMResponseError):
        llm.complete(
            agent_name="intake_agent",
            system_prompt="system",
            user_prompt="user",
            response_model=Greeting,
        )


# --- Model per agent -------------------------------------------------------------------------


@pytest.mark.parametrize(("agent_name", "env_var"), MODEL_ENV_VARS.items())
def test_model_for_agent_reads_env_var(monkeypatch, agent_name, env_var):
    monkeypatch.setenv(env_var, f"deployment-for-{agent_name}")

    assert model_for_agent(agent_name) == f"deployment-for-{agent_name}"


def test_model_for_agent_missing_env_var_raises(monkeypatch):
    monkeypatch.delenv("UNDERWRITING_MODEL_INTAKE", raising=False)

    with pytest.raises(LLMConfigError):
        model_for_agent("intake_agent")


def test_model_for_agent_unknown_agent_raises():
    with pytest.raises(LLMConfigError):
        model_for_agent("pricing_agent")


def test_importing_llm_client_needs_no_env_vars():
    source_directory = Path(__file__).resolve().parents[1] / "src"
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("ANTHROPIC_", "UNDERWRITING_"))
    }
    environment["PYTHONPATH"] = str(source_directory)

    result = subprocess.run(
        [sys.executable, "-c", "import underwriting_pipeline.llm_client"],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
