"""Shared fixtures.

- fake_llm: builds a FakeLLMClient from canned responses (and optional usage).
- applications / applications_by_id / mock_sources / mock_credit_bureau: the sample data files
  under data/, loaded once per session.
- skip_without_env: skips a live test with a clear reason when Foundry env vars are missing.
"""

import json
import os
from pathlib import Path

import pytest

from underwriting_pipeline.llm_client import FakeLLMClient, Usage

DATA_DIRECTORY = Path(__file__).resolve().parents[1] / "data"


def _load_data_file(file_name: str):
    return json.loads((DATA_DIRECTORY / file_name).read_text(encoding="utf-8"))


# ---------- fakes ----------


@pytest.fixture
def fake_llm():
    def _build(responses, usage: Usage | None = None) -> FakeLLMClient:
        if usage is None:
            return FakeLLMClient(responses=responses)
        return FakeLLMClient(responses=responses, usage=usage)

    return _build


# ---------- sample data ----------


@pytest.fixture(scope="session")
def applications() -> list[dict]:
    return _load_data_file("applications.json")


@pytest.fixture(scope="session")
def applications_by_id(applications) -> dict[str, dict]:
    return {application["application_id"]: application for application in applications}


@pytest.fixture(scope="session")
def mock_sources() -> dict:
    return _load_data_file("mock_sources.json")


@pytest.fixture(scope="session")
def mock_credit_bureau() -> dict:
    return _load_data_file("mock_credit_bureau.json")


# ---------- live tests ----------


@pytest.fixture(scope="session")
def skip_without_env():
    def _skip(required_env_vars: list[str]) -> None:
        missing = [name for name in required_env_vars if not os.environ.get(name)]
        if missing:
            pytest.skip(
                "Live test needs env vars: "
                + ", ".join(missing)
                + " (run: set -a; source .env; set +a)"
            )

    return _skip
