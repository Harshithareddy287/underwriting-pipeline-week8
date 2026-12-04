# Underwriting Pipeline — Project Context
Lab: multi-agent insurance underwriting pipeline (personal auto, mock data only).

## Locked decisions
- Architecture: fixed workflow (prompt chaining + routing). Agents in order:
  intake_agent → enrichment_agent → risk_scoring_agent → recommendation_agent
- State: SHARED STATE STORE. One CaseRecord (Pydantic) per application. Agents are standalone
  functions that return their own section; the orchestrator writes it with write_section, which
  enforces ownership (applicant / enrichment / risk / decision). Only the orchestrator sets
  status and escalation_reason.
- Agent signatures (llm is optional; None → real LLMClient):
  intake_agent(raw_application, llm=None) -> Applicant
  enrichment_agent(applicant, llm=None, sources=None) -> Enrichment
  risk_scoring_agent(applicant, enrichment, llm=None, credit_bureau=None) -> RiskAssessment
  recommendation_agent(applicant, enrichment, risk, status, llm=None) -> Decision
- LLM: Claude on Microsoft Foundry via `anthropic` SDK `AnthropicFoundry`, created with api_key and
  base_url (env ANTHROPIC_FOUNDRY_API_KEY, ANTHROPIC_FOUNDRY_BASE_URL), timeout from
  UNDERWRITING_LLM_TIMEOUT_SECONDS, max_retries=0 (our own retries must be visible in traces).
  Model per agent from UNDERWRITING_MODEL_INTAKE, UNDERWRITING_MODEL_ENRICHMENT,
  UNDERWRITING_MODEL_RISK_SCORING, UNDERWRITING_MODEL_RECOMMENDATION. Values are Foundry
  DEPLOYMENT names: intake + enrichment = claude-sonnet-5; risk scoring + recommendation =
  claude-opus-5-5-fast. Both share one endpoint and key.
- Fallback LLM (FallbackLLM): an OpenAI model on the same Azure Foundry resource, via the `openai`
  SDK (OpenAIClient in openai_client.py, Responses API, reasoning effort "low", max_retries=0,
  same timeout env var). Env: AZURE_OPENAI_BASE_URL, AZURE_OPENAI_API_KEY,
  UNDERWRITING_MODEL_FALLBACK=gpt-6-sol (a deployment name).
- Adapter pattern: agents depend only on interfaces (LLM protocol, DataSources, CreditBureau).
  LLMClient / FakeLLMClient, JSON data sources and MockCreditBureau are adapters.
- Tests and CI use FakeLLMClient only. Never call the real API in tests or CI.
- Risk score scale: 0.0–1.0. Decision bands: <0.35 APPROVE, 0.35–0.70 REFER, >0.70 DENY.
- Data: data/applications.json (APP-001…APP-008), data/mock_sources.json,
  data/mock_credit_bureau.json, linked by license number. The credit check happens inside
  risk scoring.
  APP-001 clean → APPROVE; APP-002 borderline → REFER; APP-003 DUI + claims → DENY;
  APP-004 credit bureau always times out → escalate, REFER; APP-005 times out once, recovers → APPROVE;
  APP-006 incomplete application → REFER (no LLM); APP-007 young driver, high-theft car,
  poor credit → DENY; APP-008 clean but very messy formatting → APPROVE.
- Tracing: custom Tracer, one JSON line per step in traces/<case_id>.jsonl. Fields: trace_id,
  case_id, step, agent, model, input_source, input, output, timestamp, duration_ms, tokens_used
  (= tokens_in + tokens_out), tokens_in, tokens_out, cost_usd, attempt, status (ok/error/escalated/skipped), error.
- Logging: structlog. Readable console locally; JSON lines when CI=true or LOG_FORMAT=json.
- Failure handling: timeouts on every external call; retry temporary errors up to 3 attempts
  (waits 1 s then 2 s); permanent errors escalate immediately; on escalation: risk=None,
  status=NEEDS_HUMAN_REVIEW, remaining LLM steps skipped, recommendation returns REFER without the LLM.

## Naming
- Follow PEP 8: lowercase snake_case module and file names, PascalCase classes, snake_case
  functions and variables, UPPER_SNAKE_CASE constants and environment variables.
- Use clear, descriptive names. No abbreviations or shortcuts (e.g. no "uw", "cfg", "svc",
  "resp", "tmp", "res"). Well-known acronyms are allowed: llm, api, json, id, url.
- Package: src/underwriting_pipeline/
- Modules: case_record.py, llm_client.py, data_sources.py, credit_bureau.py,
  agents/intake_agent.py, agents/enrichment_agent.py, agents/risk_scoring_agent.py,
  agents/recommendation_agent.py, orchestrator.py, tracing.py, logging_config.py,
  failure_handling.py, model_fallback.py, openai_client.py, pricing.py, analysis.py, cli.py
- CLI (no scripts/): src/underwriting_pipeline/cli.py, installed as `underwriting`
  ([project.scripts]): `underwriting run <ids>|--all`, `underwriting trace <id> [--detail|--json]`,
  `underwriting analyze <ids>|--all` (cost and latency)
- Config: config/pricing.json. Docs: docs/DESIGN.md, docs/COST_LATENCY.md
- Tests: tests/test_<module_name>.py (e.g. tests/test_intake_agent.py); live tests in
  tests/test_<module_name>_live.py

## Workflow rules
- NEVER run git commit, push, merge, rebase, or create/switch/delete branches. The user does all
  git operations. Read-only git commands (status, diff, log, branch) are fine.
- When a task is done, stop and summarize: files changed, lint/test results, and a suggested
  one-line commit message.
- Work only within the current branch's scope. Do not build ahead.
- TDD (red → green → refactor): write tests first from docs/DESIGN.md, run them, confirm they fail
  for the expected reason, then STOP so the user can commit. Implement only when asked. Never
  weaken or edit tests to make them pass. At the red stop: ruff check and ruff format --check
  pass; existing tests still pass; only the new tests fail (a collection/import error is the
  expected red). The user commits red locally and pushes only after green.
- Tests: keep them focused. Per agent: one main unit test with a hardcoded known input, a few
  guardrail edge cases, and one live test (@pytest.mark.live). Unit tests use FakeLLMClient and
  assert exact behaviour; live tests assert reasonable properties/ranges, not exact wording.
- Before finishing: ruff check, ruff format --check, pytest.
- Use the existing .venv with pip; do not use uv (no uv.lock).
- Tests follow .claude/skills/underwriting-unit-testing/SKILL.md (TDD, one assert per test,
  unit_condition_expected names, visible AAA, fakes over mocks, live tests named test_real_*).
- Coverage over counts: every behaviour, guardrail, boundary and failure path in the skill's
  edge-case checklist must have a test — never skip a needed case to stay under a number.
  As a guideline against padding: roughly 10–20 unit tests per agent and 1–3 live tests per
  agent (they may share one cached API call); prefer one whole-value compare when the
  behaviour is the whole result, and parametrize per field only when field-level failures matter.
- Never create or edit .env, never commit secrets, never print API keys.

## Branch plan
1 project-setup-ci | 2 state-and-llm-client | 3 intake-agent | 4 enrichment-agent |
5 risk-scoring-agent | 6 recommendation-agent | 7 pipeline-tracing | 8 full-pipeline |
9 cost-latency-analysis | 10 failure-handling
Extra (after 5): model-fallback (FallbackLLM in model_fallback.py; retry/escalate stay in 10)
Extra (after 8): openai-fallback (fallback model becomes gpt-6-sol via OpenAIClient in
openai_client.py)
