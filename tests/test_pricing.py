"""Unit tests for pricing: load_pricing and cost_usd (fixed prices, no real config needed)."""

import json
from pathlib import Path

import pytest

from underwriting_pipeline.pricing import cost_usd, load_pricing

REPO_ROOT = Path(__file__).resolve().parents[1]

PRICING = {
    "currency": "USD",
    "unit": "per_1m_tokens",
    "as_of": "2026-12-04",
    "source": "test prices",
    "models": {
        "claude-sonnet-5": {"input": 2.0, "output": 10.0},
        "claude-opus-5-5-fast": {"input": 8.0, "output": 40.0},
        "gpt-6": {"input": 1.0, "output": 4.0},
        "gpt-6-sol": {"input": 2.0, "output": 10.0},
    },
}


def _configured_models() -> set[str]:
    """Every deployment name in .env.example (UNDERWRITING_MODEL_* values)."""
    lines = (REPO_ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    return {
        line.split("=", 1)[1].strip() for line in lines if line.startswith("UNDERWRITING_MODEL_")
    }


# ---------- load_pricing ----------


def test_load_pricing_reads_the_json_file(tmp_path):
    path = tmp_path / "pricing.json"
    path.write_text(json.dumps(PRICING), encoding="utf-8")

    pricing = load_pricing(path)

    assert pricing == PRICING


def test_pricing_config_has_price_for_every_configured_model():
    pricing = load_pricing(REPO_ROOT / "config" / "pricing.json")

    assert _configured_models() <= set(pricing["models"])


# ---------- cost_usd ----------


def test_cost_usd_known_model_is_input_plus_output_price_per_million():
    # 1,000 x $8 / 1M + 500 x $40 / 1M = $0.008 + $0.020
    cost = cost_usd(PRICING, "claude-opus-5-5-fast", 1000, 500)

    assert cost == pytest.approx(0.028)


def test_cost_usd_no_model_costs_nothing():
    cost = cost_usd(PRICING, None, 0, 0)

    assert cost == 0.0


def test_cost_usd_dated_model_name_uses_longest_matching_prefix_price():
    # "gpt-6" ($1 per 1M input) and "gpt-6-sol" ($2) both prefix the name; gpt-6-sol must win.
    cost = cost_usd(PRICING, "gpt-6-sol-2026-11-01", 1_000_000, 0)

    assert cost == pytest.approx(2.0)


def test_cost_usd_unknown_model_returns_none():
    cost = cost_usd(PRICING, "mystery-model", 100, 20)

    assert cost is None
