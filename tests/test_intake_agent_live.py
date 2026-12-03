"""Live tests: intake_agent with the real model. Run locally with `pytest -m live`."""

import json
import os
from datetime import date
from pathlib import Path

import pytest

from underwriting_pipeline.agents.intake_agent import intake_agent

pytestmark = pytest.mark.live

DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "applications.json"
REQUIRED_ENV_VARS = [
    "ANTHROPIC_FOUNDRY_API_KEY",
    "ANTHROPIC_FOUNDRY_BASE_URL",
    "UNDERWRITING_MODEL_INTAKE",
]


@pytest.fixture(scope="module", autouse=True)
def require_live_env():
    missing = [name for name in REQUIRED_ENV_VARS if not os.environ.get(name)]
    if missing:
        pytest.skip(
            "Live test needs env vars: "
            + ", ".join(missing)
            + " (run: set -a; source .env; set +a)"
        )


def load_application(application_id: str) -> dict:
    applications = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    return next(item for item in applications if item["application_id"] == application_id)


@pytest.mark.parametrize(
    ("application_id", "full_name", "vehicle", "annual_mileage"),
    [
        ("APP-001", "Jane Doe", (2019, "honda", "civic"), 12000),
        ("APP-008", "Maria Garcia", (2020, "toyota", "camry"), 20000),
    ],
)
def test_intake_agent_normalizes_complete_application(
    application_id, full_name, vehicle, annual_mileage
):
    applicant = intake_agent(load_application(application_id))

    assert applicant.full_name == full_name
    assert applicant.date_of_birth == date(1985, 3, 15)
    assert applicant.years_licensed == 20
    assert applicant.vehicle_year == vehicle[0]
    assert (applicant.vehicle_make or "").lower() == vehicle[1]
    assert (applicant.vehicle_model or "").lower() == vehicle[2]
    assert applicant.annual_mileage == pytest.approx(annual_mileage, rel=0.05)
    assert applicant.coverage_requested == "full"
    assert applicant.missing_fields == []


def test_intake_agent_flags_missing_fields_in_incomplete_application():
    applicant = intake_agent(load_application("APP-006"))

    assert {"date_of_birth", "vehicle_year", "vehicle_make", "vehicle_model"} <= set(
        applicant.missing_fields
    )
