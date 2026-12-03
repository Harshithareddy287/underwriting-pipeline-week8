# Underwriting Pipeline

A multi-agent insurance underwriting pipeline for personal auto applications, using mock data only.
A fixed workflow runs four agents in order (intake → enrichment → risk scoring → recommendation).
They share one case record per application, and each LLM call goes to Claude on Microsoft Foundry.

## Requirements

- Python 3.14

## Setup

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Then open `.env` and fill in `ANTHROPIC_FOUNDRY_API_KEY` and `ANTHROPIC_FOUNDRY_BASE_URL` with
the values from your Microsoft Foundry resource. Never commit `.env`.

## Lint and tests

```bash
ruff check .
ruff format --check .
pytest -v
```

Unit tests and CI use a fake LLM client and never call the real API. The live tests call
Foundry and run only on your machine:

```bash
set -a; source .env; set +a
pytest -m live -v
```

## Models per agent

The values are Foundry deployment names. All agents share one endpoint and key.

| Agent                | Environment variable                | Deployment             |
|----------------------|-------------------------------------|------------------------|
| intake_agent         | `UNDERWRITING_MODEL_INTAKE`         | `claude-sonnet-5`      |
| enrichment_agent     | `UNDERWRITING_MODEL_ENRICHMENT`     | `claude-sonnet-5`      |
| risk_scoring_agent   | `UNDERWRITING_MODEL_RISK_SCORING`   | `claude-opus-5-5-fast` |
| recommendation_agent | `UNDERWRITING_MODEL_RECOMMENDATION` | `claude-opus-5-5-fast` |

## Branch plan

1. project-setup-ci
2. state-and-llm-client
3. intake-agent
4. enrichment-agent
5. risk-scoring-agent
6. recommendation-agent
7. pipeline-tracing
8. full-pipeline
9. cost-latency-analysis
10. failure-handling
