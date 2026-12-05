# Underwriting Pipeline

[![CI](https://github.com/Harshithareddy287/underwriting-pipeline-week8/actions/workflows/ci.yml/badge.svg)](https://github.com/Harshithareddy287/underwriting-pipeline-week8/actions/workflows/ci.yml)

A multi-agent insurance underwriting pipeline for personal auto applications, using mock data
only. Four LLM agents run in a fixed workflow: **intake → enrichment → risk scoring →
recommendation**. The result is a decision of **APPROVE**, **DENY** or **REFER** (refer to a human
underwriter), with a rationale. Every step is traced, priced and timed. Failures are retried,
then escalated to a person, never guessed.

## Architecture

```mermaid
flowchart LR
    A[raw application] --> I[intake_agent]
    I -->|missing fields| R
    I --> E[enrichment_agent]
    E --> S[risk_scoring_agent]
    S -.-> C[(credit bureau)]
    S --> R[recommendation_agent]
    R --> D{APPROVE / DENY / REFER}
```

- **Workflow, not an autonomous agent.** The pipeline uses prompt chaining with one routing step.
  If intake finds missing fields, the case is escalated, enrichment and risk scoring are skipped,
  and recommendation returns REFER.
- **Shared state store.** Each application has one `CaseRecord` (Pydantic). Each agent is a
  standalone function that returns its own section. The orchestrator writes that section with
  `write_section`, which checks that the agent owns it:

  | Section | Owner |
  |---|---|
  | `applicant` | `intake_agent` |
  | `enrichment` | `enrichment_agent` |
  | `risk` | `risk_scoring_agent` |
  | `decision` | `recommendation_agent` |

  Only the orchestrator sets `status` and `escalation_reason`.
- **Models per agent.** All models are deployments on the same Azure Foundry resource. If a call
  to the primary model fails with a temporary error, `FallbackLLM` makes the same call on the
  fallback model.

  | Agent | Model (deployment) |
  |---|---|
  | intake, enrichment | `claude-sonnet-5` |
  | risk scoring, recommendation | `claude-opus-5-5-fast` |
  | fallback for all agents | `gpt-6-sol` (OpenAI Responses API) |
- **Guardrails in code.**
  - `risk_score` must be between 0.0 and 1.0.
  - Score bands: below 0.35 is APPROVE, 0.35–0.70 is REFER, above 0.70 is DENY. If the LLM's
    decision conflicts with the band, the result is REFER.
  - Recommendation returns REFER without calling the LLM in these cases: missing fields, no
    applicant, enrichment or risk, an escalated case, or risk confidence below 0.5.
- **Adapters.** Agents depend only on interfaces (the `LLM` protocol, `DataSources` and
  `CreditBureau`), so tests can swap in fakes.

Details and trade-offs are in [docs/DESIGN.md](docs/DESIGN.md).

## Features

- **Tracing.** Each step attempt writes one JSON line to `traces/<case_id>.jsonl`. The line
  records the agent, model, input source, input and output, duration, tokens in, out and used,
  cost in USD, attempt number and status (`ok`, `error`, `escalated` or `skipped`).
- **Cost and latency analysis.** `underwriting analyze` reports totals per case and averages per
  step. It also shows overall average, minimum and maximum, the cases over the 5 s real-time
  target, the projected cost for 1,000 and 100,000 applications, and throughput. Prices come
  from [config/pricing.json](config/pricing.json).
- **Failure handling.**
  - Every external call has a timeout.
  - Temporary errors get up to 3 attempts per step, waiting 1 s and then 2 s between them.
    Permanent errors are not retried.
  - After the last failed attempt, the case is escalated to `NEEDS_HUMAN_REVIEW` with the
    reason. Later steps are traced as `skipped`, and recommendation returns REFER.
- **Model fallback.** On a temporary error, the same call goes to `gpt-6-sol`. It never falls
  back on authentication or configuration errors.
- **CLI.** The `underwriting` command has three subcommands: `run`, `trace` and `analyze`.
- **Structured logging** with structlog. Output is readable on the console locally, and JSON
  lines when `CI=true` or `LOG_FORMAT=json`.

## Setup

You need Python 3.14. Use the virtual environment with pip; this project does not use uv.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env               # then fill in the values; never commit .env
```

| Variable | Purpose |
|---|---|
| `ANTHROPIC_FOUNDRY_API_KEY` | API key for the Claude deployments on Azure Foundry |
| `ANTHROPIC_FOUNDRY_BASE_URL` | Foundry Anthropic endpoint (`https://<resource>.services.ai.azure.com/anthropic`) |
| `UNDERWRITING_MODEL_INTAKE` | Deployment for intake (`claude-sonnet-5`) |
| `UNDERWRITING_MODEL_ENRICHMENT` | Deployment for enrichment (`claude-sonnet-5`) |
| `UNDERWRITING_MODEL_RISK_SCORING` | Deployment for risk scoring (`claude-opus-5-5-fast`) |
| `UNDERWRITING_MODEL_RECOMMENDATION` | Deployment for recommendation (`claude-opus-5-5-fast`) |
| `AZURE_OPENAI_BASE_URL` | Foundry OpenAI endpoint for the fallback (`.../openai/v1`) |
| `AZURE_OPENAI_API_KEY` | API key for the fallback deployment |
| `UNDERWRITING_MODEL_FALLBACK` | Fallback deployment (`gpt-6-sol`) |
| `UNDERWRITING_LLM_TIMEOUT_SECONDS` | Timeout for each LLM call, in seconds (e.g. `60`) |
| `LOG_FORMAT` | `console` (readable) or `json` |

## Usage

Load `.env` first:

```bash
set -a; source .env; set +a
```

| Command | What it does |
|---|---|
| `underwriting run APP-001 APP-002 APP-003` | Runs the listed applications and prints a summary table. |
| `underwriting run --all` | Runs all 8 applications. |
| `underwriting trace APP-001` | Shows a case's trace as a table, with one row per step attempt and totals. |
| `underwriting trace APP-001 --detail` | Also prints each step's full input and output. |
| `underwriting trace APP-001 --json` | Prints the raw trace lines (JSON Lines). |
| `underwriting analyze --all` | Shows cost, latency and retries across all traced cases. |
| `underwriting run APP-004 APP-005 --simulate-failures` | Failure demo. APP-004's credit check times out on every attempt and is escalated (REFER). APP-005 times out once and recovers (APPROVE). |

`run` writes `cases/<id>.json` and `traces/<id>.jsonl`, replacing earlier output for the same
cases. Both folders are gitignored. Add `--help` to any command for its options.

## Mock data

All data is fictional. The three files are linked by license number:

- [data/applications.json](data/applications.json): the 8 raw applications, APP-001 to APP-008.
- [data/mock_sources.json](data/mock_sources.json): driving records, claims history and vehicle
  ratings, used by enrichment.
- [data/mock_credit_bureau.json](data/mock_credit_bureau.json): the credit tier for each license,
  used by risk scoring.

| ID | Profile | Expected | Exercises |
|---|---|---|---|
| APP-001 | Clean, experienced driver (20 yrs), Honda Civic | APPROVE | Happy path |
| APP-002 | Newer driver (2 yrs), 1 minor violation, 28k miles, fair credit | REFER | Borderline judgment |
| APP-003 | DUI, 2 at-fault accidents, 3 claims, poor credit | DENY | Clear high risk |
| APP-004 | Clean profile; credit bureau always times out* | REFER (escalated) | Retry → escalate |
| APP-005 | Clean profile; credit bureau times out once* | APPROVE | Retry → recover |
| APP-006 | Missing date of birth and vehicle | REFER (later steps skipped) | Missing-data routing |
| APP-007 | Age 20, licensed 1 yr, high-theft Charger, poor credit | DENY | High risk without a DUI |
| APP-008 | Clean profile, very messy formatting | APPROVE | Intake normalization |

\* The timeouts happen only with `--simulate-failures`. Without the flag, the mock credit bureau
always answers.

## Testing

```bash
pytest                 # unit tests: fakes only, no API calls (live tests are excluded by default)
pytest -m live -v -rs  # live tests against the real models (needs .env loaded)
ruff check .           # lint
ruff format --check .  # formatting
```

- **Unit tests** use `FakeLLMClient`, fake data sources and fake credit bureaus, so they make no
  network calls and never really wait.
- **Live tests** are in `tests/test_*_live.py` and named `test_real_*`. They check that the real
  model's output is reasonable, not its exact wording.
- **TDD.** Each feature starts with failing tests (red), which are committed. Then comes the
  minimal code to pass (green).
- **Testing standard.** The rules are in
  [.claude/skills/underwriting-unit-testing/SKILL.md](.claude/skills/underwriting-unit-testing/SKILL.md):
  one assert per test, `unit_condition_expected` names, visible Arrange / Act / Assert, and
  fakes over mocks.

## CI

GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs on every push and on
pull requests to `main`. It runs `ruff check`, `ruff format --check` and `pytest` on Python 3.14.
Live tests are excluded, and no secrets are needed.

## Results

The figures below come from one real run of all 8 applications. The full analysis is in
[docs/COST_LATENCY.md](docs/COST_LATENCY.md).

| Metric | Value |
|---|---|
| Average cost per application | $0.0260 ($26.02 per 1,000) |
| Average latency | 4.57 s (min 1.64 s, max 6.46 s) |
| Over the 5 s real-time target | 3 of 8 cases |
| Sequential throughput | 788 applications per hour |

- **Real-time.** The average meets the 5 s target, but complex cases do not. Shorter intake
  prompts, running enrichment and the credit check in parallel, and capping rationale length
  would help.
- **Batch.** Batch APIs and standard (not fast) Opus would make it about 67% cheaper per
  application.
- **Recommendation.** Use a hybrid: real-time for online quotes, batch for renewals and bulk
  re-scoring.

## Project structure

```
src/underwriting_pipeline/
├── agents/
│   ├── intake_agent.py          # normalizes a raw application into an Applicant
│   ├── enrichment_agent.py      # external records + risk flags
│   ├── risk_scoring_agent.py    # credit check + LLM risk score (0.0–1.0)
│   └── recommendation_agent.py  # APPROVE / DENY / REFER with guardrails
├── case_record.py               # CaseRecord, section ownership, CaseStore
├── orchestrator.py              # run_case: workflow, routing, retries, escalation
├── llm_client.py                # LLM protocol, Foundry (Claude) client, FakeLLMClient
├── openai_client.py             # fallback client (openai SDK, Responses API)
├── model_fallback.py            # FallbackLLM: primary, then fallback on temporary errors
├── data_sources.py              # driving record, claims history, vehicle rating (JSON)
├── credit_bureau.py             # credit tier per license; MockCreditBureau
├── failure_handling.py          # with_retry, temporary vs permanent errors
├── tracing.py                   # TraceRecord, TraceWriter, tracing wrappers
├── pricing.py                   # token prices and cost per call
├── analysis.py                  # cost and latency over trace lines
├── logging_config.py            # structlog setup (console or JSON)
└── cli.py                       # the `underwriting` command
tests/    # unit tests (test_<module>.py) and live tests (test_<module>_live.py)
data/     # mock applications, sources and credit bureau
config/   # pricing.json
docs/     # DESIGN.md, COST_LATENCY.md
```
