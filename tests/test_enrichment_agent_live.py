"""Live tests: enrichment_agent with the real model. Run locally with `pytest -m live -v -rs`.

Records come from data/mock_sources.json (default JsonDataSources). Each application is sent to
the model once per module (cached), so there are three real calls.
"""

from functools import cache

import pytest

from underwriting_pipeline.agents.enrichment_agent import enrichment_agent
from underwriting_pipeline.case_record import Applicant

pytestmark = pytest.mark.live

REQUIRED_ENV_VARS = [
    "ANTHROPIC_FOUNDRY_API_KEY",
    "ANTHROPIC_FOUNDRY_BASE_URL",
    "UNDERWRITING_MODEL_ENRICHMENT",
]

# Hardcoded applicants (as intake would produce them), so no intake call is made here.
APPLICANTS = {
    "APP-001": Applicant(
        license_number="TX-D1000001", vehicle_year=2019, vehicle_make="Honda", vehicle_model="Civic"
    ),
    "APP-003": Applicant(
        license_number="TX-D1000003", vehicle_year=2016, vehicle_make="Ford", vehicle_model="F-150"
    ),
    "APP-007": Applicant(
        license_number="TX-D1000007",
        vehicle_year=2023,
        vehicle_make="Dodge",
        vehicle_model="Charger",
    ),
}

CLEAN_DRIVER_FORBIDDEN_FLAGS = {"dui", "frequent_claims", "multiple_at_fault_accidents"}
DUI_DRIVER_REQUIRED_FLAGS = {"dui", "multiple_at_fault_accidents"}


@pytest.fixture(scope="module")
def real_enrichment(skip_without_env):
    skip_without_env(REQUIRED_ENV_VARS)

    @cache
    def _run(application_id: str):
        return enrichment_agent(APPLICANTS[application_id])

    return _run


# ---------- enrichment_agent: real model ----------


def test_real_enrichment_agent_clean_driver_has_no_serious_flags(real_enrichment):
    enrichment = real_enrichment("APP-001")

    assert set(enrichment.risk_flags) & CLEAN_DRIVER_FORBIDDEN_FLAGS == set()


def test_real_enrichment_agent_dui_and_claims_flags_dui_and_multiple_accidents(real_enrichment):
    enrichment = real_enrichment("APP-003")

    assert DUI_DRIVER_REQUIRED_FLAGS <= set(enrichment.risk_flags)


def test_real_enrichment_agent_high_theft_car_flags_high_theft_vehicle(real_enrichment):
    enrichment = real_enrichment("APP-007")

    assert "high_theft_vehicle" in enrichment.risk_flags
