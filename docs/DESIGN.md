# Underwriting Pipeline — Design

## 1. Overview
Personal auto insurance underwriting with mock data. Four agents in a fixed workflow
(prompt chaining + routing):

intake_agent → enrichment_agent → risk_scoring_agent → recommendation_agent

Following Anthropic's *Building Effective Agents*, we use a **workflow** (fixed code paths), not an
autonomous agent: the steps are fixed and every decision must be auditable. An event-driven/queue
design (integration article, Use Case 4) was considered; a queue in front of risk scoring is the
scaling path for high-volume batch (Use Cases 3, 7).

**Build order (per the lab):** each agent built and tested alone (branches 3–6) → intake +
enrichment connected and traced (7) → risk scoring, then recommendation, added one at a time (8)
→ failure handling last (10). Tests are written before code (TDD).

## 2. State: shared state store
Each application has one **CaseRecord** (Pydantic). Agents are standalone functions that return
their own section; the orchestrator reads inputs from the CaseRecord, calls the agent, and writes
the result back with `write_section`, which enforces section ownership.

**Why:**
- **Audit trail:** the whole case (input, enrichment, score, decision) is in one record.
- **Escalation:** the orchestrator sets `status = NEEDS_HUMAN_REVIEW` and `escalation_reason` when
  a step fails or data is missing; agents never set status.
- **Routing:** after intake, if `applicant.missing_fields` is not empty, the orchestrator sets
  `status = NEEDS_HUMAN_REVIEW` with `escalation_reason = "missing fields: <list>"`, skips
  enrichment and risk scoring (traced as `skipped`), and recommendation returns REFER without
  calling the LLM. This is the routing step of "prompt chaining + routing".
- **Trace linking and review:** traces share `case_id`; a reviewer sees the whole case in one place.
- **Decoupling:** agents depend on the record's schema, not on each other's outputs.

**Rejected alternative: message passing.** Case history would be split across handoffs, and
failure flags would have to be passed through every step by hand.

**Trade-off:** agents could overwrite each other's data. Prevented by section ownership (enforced
in code) and Pydantic validation on every write.

**Storage:** in memory during a run; saved to `cases/<case_id>.json`.

## 3. Data contract

| Agent | Reads | Writes (owned section) | Model |
|---|---|---|---|
| intake_agent | raw_application | applicant: normalized fields, missing_fields | claude-sonnet-5 |
| enrichment_agent | applicant, mock sources | enrichment: driving record, claims, vehicle rating, risk_flags | claude-sonnet-5 |
| risk_scoring_agent | applicant, enrichment, mock credit bureau API | risk: credit_tier, risk_score (0.0–1.0), risk_factors, confidence | claude-opus-5-5-fast |
| recommendation_agent | all sections, status | decision: APPROVE / DENY / REFER, rationale | claude-opus-5-5-fast |
| Orchestrator | — | case_id, trace_id, status, escalation_reason | — |

**LLM reasoning step per agent:**
- **intake_agent:** normalizes messy input into structured fields.
- **enrichment_agent:** interprets the driving, claims and vehicle records into `risk_flags`.
- **risk_scoring_agent:** produces `risk_score`, `risk_factors` and `confidence`.
- **recommendation_agent:** proposes the decision and writes the rationale (skipped when a
  REFER-without-LLM case applies, §5).

```
intake_agent(raw_application, llm=None) -> Applicant
enrichment_agent(applicant, llm=None, sources=None) -> Enrichment
risk_scoring_agent(applicant, enrichment, llm=None, credit_bureau=None) -> RiskAssessment
recommendation_agent(applicant, enrichment, risk, status, llm=None) -> Decision
```
`llm=None` uses the real LLMClient, so `intake_agent(raw_application)` works as the lab shows.
`llm`, `sources` and `credit_bureau` are passed in so tests can swap them.

**Status values:** NEW → IN_PROGRESS → COMPLETED, or NEEDS_HUMAN_REVIEW if escalated. An ordinary
REFER from the bands (e.g. APP-002) ends COMPLETED; an escalated case stays NEEDS_HUMAN_REVIEW
after recommendation runs.

## 4. LLM integration
- Claude on Microsoft Foundry via `AnthropicFoundry` (`api_key` + `base_url` from env). Both
  deployments share one endpoint and key.
- Model per agent from env vars (`UNDERWRITING_MODEL_*`); values are Foundry deployment names.
- Client timeout from `UNDERWRITING_LLM_TIMEOUT_SECONDS`; SDK `max_retries=0`, so the SDK never
  retries silently: our own retries (§7) are visible in traces.
- **Routing:** Sonnet 5 for the simpler steps (intake, enrichment); Opus 5.5 fast for the
  judgment steps (risk scoring, recommendation).
- **Model fallback:** `FallbackLLM(primary, fallback)` wraps the `LLM` protocol. It falls back
  only on temporary errors from the primary (timeout, 529 overloaded, `LLMResponseError`; the
  `TEMPORARY_ERRORS` list is unchanged), never on authentication errors; if both fail, the
  fallback's error is raised, chained from the primary's. The orchestrator builds it; retry and
  escalation stay in §7 (branch 10).
- **Fallback model:** `OpenAIClient` (`openai_client.py`), an adapter over the official `openai`
  SDK: `OpenAI(base_url=AZURE_OPENAI_BASE_URL, api_key=AZURE_OPENAI_API_KEY)`, created on first
  use, with `max_retries=0` and the same `UNDERWRITING_LLM_TIMEOUT_SECONDS` timeout. It calls the
  Responses API on deployment `UNDERWRITING_MODEL_FALLBACK` (`gpt-6-sol`) with reasoning effort
  `"low"`, and parses the reply like `LLMClient` (`parse_json_response`). A missing base URL or
  key raises `LLMConfigError`; an invalid reply raises `LLMResponseError`.
  **Why:** a different model family from the Claude primaries, so a Claude-specific problem
  (overload, a bad deployment, a model quirk) does not take out the fallback too.
  **Trade-off:** it is deployed on the same Foundry resource, so a full resource outage affects
  both primary and fallback.
  `build_default_llm()` fails fast: it raises `LLMConfigError` when `UNDERWRITING_MODEL_FALLBACK`
  is missing, before any case runs.
- **Adapter pattern:** `LLMClient` wraps the Foundry SDK; agents depend only on the `LLM` protocol,
  so `FakeLLMClient` replaces it in tests. Data sources and the credit bureau follow the same pattern.
- **Testing:** unit tests and CI use `FakeLLMClient` (no real API). Each agent also has a live
  test (`pytest -m live`, local only) that checks the real model's output is reasonable.
- **CI:** GitHub Actions runs lint and all unit tests on every push and pull request.

## 5. Guardrails (enforced in code)
- `risk_score` must be 0.0–1.0 (Pydantic).
- Recommendation returns **REFER without calling the LLM** if: `missing_fields` is not empty,
  enrichment or risk is missing, status is NEEDS_HUMAN_REVIEW, or `risk.confidence` < 0.5 (the
  model is unsure). The rationale names the reason.
- Otherwise the LLM proposes the decision and rationale; code checks it against the bands
  (< 0.35 APPROVE, 0.35–0.70 REFER, > 0.70 DENY). On conflict, the result is REFER, with the
  conflict noted.

## 6. Tracing and logging
A custom tracer (`TraceWriter` in `tracing.py`) writes one JSON line per step to `traces/<case_id>.jsonl`, using the course
fields (step, agent, input, output, duration_ms, tokens_used, timestamp) plus: `trace_id`/`case_id`
(link steps and record), `model` (routing/cost audit), `input_source` (data lineage),
`tokens_in`/`tokens_out` (priced differently), `cost_usd` (Part 4), `attempt` (retries),
`status` (ok / error / escalated / skipped), `error` (reason). `tokens_used` = `tokens_in + tokens_out`.

**How trace data leaves the agents (adapter/decorator pattern).** Agents return only their
section, so the orchestrator passes wrapped adapters through the existing `llm` and
`credit_bureau` parameters:
- **`TracingLLM`** wraps the LLM and only traces (no retries): it collects the model actually
  used (the fallback deployment when `FallbackLLM` fell back) and the token usage of the calls
  made during a step attempt, and the orchestrator puts them on that attempt's line.
- **`TracingCreditBureau`** only traces (no retries): it times the bureau call, and the
  orchestrator writes it as its own `credit_check` line (input_source `credit_bureau_api`), so
  external API latency is visible.
- **Orchestrator:** retries each step (§7) and writes one line per step attempt: input
  section(s), output section, duration_ms, `attempt`, status. Status is `ok` for a successful
  attempt, `error` for a failed attempt that will be retried, and `escalated` for the final failed
  attempt (retries exhausted, or a permanent error). A step the orchestrator does not run writes a
  line with status `skipped` and the reason in `error`. In a missing-fields case the intake line is
  `ok` (intake succeeded; routing is the orchestrator's decision) and enrichment is `skipped`.

Agents stay unaware of tracing and retries; their signatures do not change, and unit tests pass
`FakeLLMClient` directly. Logging uses structlog: readable locally, JSON when `CI=true` or
`LOG_FORMAT=json`.

`duration_ms` is rounded to 1 decimal place.

**CLI** (`src/underwriting_pipeline/cli.py`, installed as `underwriting` via `[project.scripts]`):
- `underwriting run APP-001 APP-002` or `underwriting run --all`: runs the chosen applications from
  `data/applications.json` (an unknown id exits 2 and runs nothing), deleting each chosen case's old
  `traces/<id>.jsonl` and `cases/<id>.json` first. A case that raises is reported and the others
  still run (exit 1 at the end). Prints a summary: case, status, decision, total ms, total tokens.
  `--simulate-failures` makes the mock credit bureau time out for APP-004 and APP-005 (§7 demo).
- `underwriting trace APP-001`: prints a case's trace as a readable table (used for the Part 3
  screenshots): a header (case, trace_id, final status and decision when known), one row per step
  with totals, and an "Outputs" section summarising each step's output or skip/error reason.
  `--detail` adds each step's full input and output; `--json` prints the raw lines.
- `underwriting analyze APP-001 APP-002` or `underwriting analyze --all` (every trace in
  `traces/`): the cost and latency tables of §9. A missing trace exits 1 with a clear message.

## 7. Failure handling (integration article, Use Case 5)
- **Timeouts** on every external call (credit bureau ~3 s; LLM client timeout), so nothing blocks
  indefinitely.
- **Retry:** `failure_handling.py` holds the retry function (`with_retry`) and the temporary vs
  permanent error lists. Retry lives in the orchestrator: one `with_retry` per step (intake,
  enrichment, risk scoring, recommendation); the tracing wrappers (§6) only trace. Each step gets
  up to 3 attempts, waiting 1 s then 2 s; `run_case(sleep=...)` injects the sleep, so unit tests
  never wait. Only temporary errors are retried (timeouts, rate limits, invalid JSON); permanent
  errors (authentication, configuration) are not retried.
  - **Temporary:** timeouts, connection errors, rate limits and 5xx/overloaded errors from both
    SDKs (`anthropic` and `openai`); `LLMResponseError` (invalid or unparseable reply);
    `CreditBureauTimeoutError`; the built-in `TimeoutError`.
  - **Permanent:** everything else, e.g. `SourceRecordNotFoundError`, `ValueError`,
    `LLMConfigError`, authentication and bad-request errors. Raised at once, with no wait.
  - Worst case for an invalid reply: 3 attempts × (primary + fallback) = 6 model calls.
  - **Trade-off:** a retried risk step calls the credit bureau again; with a real bureau, cache the
    report per case so a retry does not pull credit twice (not built now).
- **Trace lines per attempt:** each failed attempt is an `error` line with its `attempt` number;
  the final failed attempt is `escalated` instead; a successful attempt is `ok` with its number.
  When a risk-step attempt fails in the credit bureau, only a `credit_check` line is written for
  that attempt (the risk LLM was not called, so there is no `risk_scoring` line).
- **Escalate:** after the final attempt (or a permanent error) the orchestrator calls
  `record.escalate("<step> failed after <n> attempt(s): <error>")`, where `<step>` is the step
  that failed (`credit_check` for a bureau failure) and `<error>` is the last error's message.
  `run_case` does not raise for a step failure; it returns the escalated record.
- **Sections:** the failed step's section and all skipped sections stay None (APP-004: `risk = None`).
- **Fall back:** the remaining steps except recommendation are skipped (traced `skipped`, with the
  escalation reason). Recommendation still runs and returns REFER without the LLM (the status is
  NEEDS_HUMAN_REVIEW), even when earlier sections are None (intake failed → `applicant = None`).
  The status stays NEEDS_HUMAN_REVIEW. If recommendation itself fails after retries, the case is
  escalated and `decision` stays None.
- **Missing data** is routed the same way (see §2 Routing): `escalation_reason = "missing fields:
  <list>"`, enrichment and risk scoring are skipped, and recommendation returns REFER without the LLM.
- Result: no crash, no guessed score, no silent wrong answer. Every failure is traced and sent to
  a person.
- **Part 5 demo:** `underwriting run APP-004 APP-005 --simulate-failures` uses
  `MockCreditBureau(fail_times={"TX-D1000004": 1000, "TX-D1000005": 1})`. APP-004 times out on
  every attempt: `credit_check` error 1, error 2, escalated 3 → risk scoring skipped → REFER,
  NEEDS_HUMAN_REVIEW. APP-005 times out once and recovers on attempt 2 → APPROVE, COMPLETED.
  `underwriting trace` shows the `attempt` column; `underwriting analyze` counts retries per case
  (error and escalated lines). In the analysis a case is NEEDS_HUMAN_REVIEW if any line is
  `skipped` or `escalated`, otherwise COMPLETED (an error followed by a successful retry is a
  recovery).

## 8. Test applications
Data files: `data/applications.json`, `data/mock_sources.json`, `data/mock_credit_bureau.json`
(linked by license number).

| Case | Profile | Expected |
|---|---|---|
| APP-001 | Clean, experienced driver | APPROVE |
| APP-002 | Newer driver, minor violation, high mileage | REFER |
| APP-003 | DUI + multiple at-fault claims | DENY |
| APP-004 | Clean profile; credit bureau times out on every attempt | Escalate → REFER |
| APP-005 | Clean profile; credit bureau times out once, then succeeds | Recovers → APPROVE |
| APP-006 | Incomplete application (missing required fields) | Intake flags missing fields → REFER (later steps skipped) |
| APP-007 | Young, newly licensed, high-theft car, poor credit | DENY |
| APP-008 | Clean profile, very messy formatting | APPROVE |

APP-001, APP-002 and APP-003 are the three Part 3 traces (one per decision).

## 9. Cost and latency method
- **Prices** live in `config/pricing.json`: provider list prices (Anthropic, OpenAI) in USD per
  1M input and output tokens per model, with an `as_of` date. Azure billing may differ slightly.
  Models: claude-sonnet-5 (intake, enrichment), claude-opus-5-5-fast (risk scoring,
  recommendation) and gpt-6-sol (the fallback, §4).
- `pricing.py`: `load_pricing()` and `cost_usd(pricing, model, tokens_in, tokens_out)`. A model is
  matched by its exact key, otherwise by the longest key its name starts with (a dated name such
  as `gpt-6-sol-2026-11-01` → `gpt-6-sol`). No model (no LLM call) costs 0.0; an unknown model
  gives None.
- Cost per step = tokens_in × input price + tokens_out × output price (per 1M tokens); cost per
  case = sum. The orchestrator writes `cost_usd` on every trace line; an unknown model gives None
  and a structlog warning, and the case still runs.
- Latency per case = sum of step `duration_ms` (the steps run one after another).
- Real-time target used for the verdict: under 5 s per case (stated assumption). Batch: no
  per-case limit; judged on cost per 1,000 cases.
- `analysis.py` (pure functions over trace lines) and `underwriting analyze` report: per case
  (total ms, tokens in/out, cost, status/decision); per step (average ms, tokens and cost, and its
  share of total cost and time); overall (average, min and max case latency and cost); the cases
  over the 5 s target; projected cost per 1,000 and per 100,000 applications; and sequential batch
  throughput (applications per hour at the average latency).
- Failure path: APP-004's worst case (~3 × 3 s timeouts + 1 s + 2 s waits ≈ 12 s for the credit
  check alone) exceeds the 5 s real-time target, a point for the Part 4 verdict.
- Results and the real-time vs batch conclusion: `docs/COST_LATENCY.md`, written after the real
  run.

## 10. Assumptions
- **Mock data only:** no datasets were provided, and real underwriting data (MVRs, claims,
  credit) needs licensed access.
- **Replaceable sources:** mock sources and the mock credit bureau (with configurable latency and
  a timeout fault flag) sit behind adapters, so a real provider could replace them without
  changing the agents.
