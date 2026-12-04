"""Token prices and the cost of one LLM call (DESIGN.md §9).

Prices live in ``config/pricing.json``: provider list prices in USD per 1M input and output
tokens per model, with an ``as_of`` date. A model is matched by its exact key, otherwise by the
longest key its name starts with, so a dated name such as ``gpt-6-sol-2026-11-01`` uses the
``gpt-6-sol`` price.
"""

import json
from pathlib import Path
from typing import Any

DEFAULT_PRICING_PATH = Path("config/pricing.json")
TOKENS_PER_PRICE_UNIT = 1_000_000


def load_pricing(path: Path | str = DEFAULT_PRICING_PATH) -> dict[str, Any]:
    """Read the pricing file (relative paths are from the current folder, the repo root)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _model_prices(pricing: dict[str, Any], model: str) -> dict[str, float] | None:
    """Prices for ``model``: the exact key, else the longest key it starts with, else None."""
    models = pricing["models"]
    if model in models:
        return models[model]
    prefixes = [key for key in models if model.startswith(key)]
    return models[max(prefixes, key=len)] if prefixes else None


def cost_usd(
    pricing: dict[str, Any], model: str | None, tokens_in: int, tokens_out: int
) -> float | None:
    """Cost of one call in USD. No model (no LLM call) costs 0.0; an unknown model gives None."""
    if model is None:
        return 0.0
    prices = _model_prices(pricing, model)
    if prices is None:
        return None
    return (
        tokens_in / TOKENS_PER_PRICE_UNIT * prices["input"]
        + tokens_out / TOKENS_PER_PRICE_UNIT * prices["output"]
    )
