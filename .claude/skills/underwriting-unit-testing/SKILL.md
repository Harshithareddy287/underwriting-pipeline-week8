---
name: "underwriting-unit-testing"
description: "Test standard for the multi-agent underwriting pipeline: TDD, Arrange-Act-Assert, one assert per test, unit_condition_expected names, fakes over mocks (FakeLLMClient, fake sources, fake credit bureau, exploding fakes), live tests marked live. Use when writing, reviewing or refactoring any test in this repo."
---

# Underwriting pipeline: unit testing standard

Project test standard for `underwriting_pipeline` (intake, enrichment, risk scoring,
recommendation, orchestrator, tracing, failure handling). Adapted from the course's
Arrange-Act-Assert standard. Use it for every new test, every test review, and every TDD step
(write the next failing test, then the minimal code).

## The ten rules

1. **One behaviour per test, one assert per test.** If a test needs two asserts, it is two tests.
2. **The name is the specification:** `test_<unit>_<condition>_<expected>`. A reader knows what
   broke from the name alone.
3. **Arrange, Act, Assert are visibly separate:** blank lines between phases. No `if` or `for`
   in a test body.
4. **Fakes over mocks.** Agents get their dependencies as parameters (`llm`, `sources`,
   `credit_bureau`), so tests pass small deterministic fakes. No `patch()` of module internals.
5. **Unit tests are fast and free; real calls are `live`.** Anything that calls Foundry is
   marked `@pytest.mark.live`, lives in `*_live.py`, and its functions are named `test_real_*`.
   CI runs only `-m "not live"`.
6. **Known bugs are `xfail(strict=True, reason=...)`.** Never skip or delete a test to get
   green. `skip` is only for a missing environment (no API key).
7. **Deterministic or it doesn't ship.** No real time, sleeps, network or shared state in unit
   tests. Inject the sleep/clock; use `tmp_path`; use `pytest.approx` for floats (scores, costs).
8. **Test edges deliberately** (checklist below): missing fields, score band boundaries, invalid
   input, LLM not called, retries, input not mutated.
9. **Shared data at module top in CAPS; helpers prefixed `_`.** Shared fakes and data loaders
   live in `tests/conftest.py`.
10. **Group by unit with section comments** (`# ---------- intake_agent ----------`), unit
    tests first, live tests in their own file.

---

## 1. One assert per test

Split by observable behaviour. For a model with many fields, **parametrize with ids**: one
assert, one failure per broken field.

```python
RAW_APPLICATION = {
    "application_id": "APP-001",
    "name": "jane DOE",
    "dob": "03/15/1985",
    "license_number": "TX-D1000001",
    "license_state": "tx",
    "years_licensed": "20 years",
    "vehicle": "2019 honda civic",
    "annual_mileage": "12k miles",
    "coverage_requested": "full coverage",
}

EXPECTED_FIELDS = [
    ("full_name", "Jane Doe"),
    ("date_of_birth", date(1985, 3, 15)),
    ("license_state", "TX"),
    ("years_licensed", 20),
    ("vehicle_year", 2019),
    ("vehicle_make", "Honda"),
    ("vehicle_model", "Civic"),
    ("annual_mileage", 12000),
    ("coverage_requested", "full"),
]

# ---------- intake_agent: normalization ----------
@pytest.mark.parametrize("field, expected", EXPECTED_FIELDS, ids=[f for f, _ in EXPECTED_FIELDS])
def test_intake_agent_messy_application_normalizes_field(fake_llm, field, expected):
    llm = fake_llm({"intake_agent": _normalized_applicant()})

    applicant = intake_agent(RAW_APPLICATION, llm=llm)

    assert getattr(applicant, field) == expected
```

Bad: one test with eleven asserts; the first failure hides the rest.

### Allowed ways to keep one assert
- **Whole value** when the behaviour is the whole value: `assert case.decision == Decision(...)`.
- **Project then compare:** `assert [line["step"] for line in trace] == ["intake", "enrichment"]`.
- **Set membership** when order doesn't matter: `assert set(applicant.missing_fields) == {"date_of_birth", "vehicle_year"}`.
- **Parametrize with `ids=`** over many cases.
- **`pytest.raises`** counts as the assert.

### "Must not be called": exploding fakes
Recommendation must return REFER **without calling the LLM** for escalated cases. Prove it with
an LLM that fails the test if called, and keep the return value in a separate test:

```python
class _ExplodingLLM:
    def complete(self, **_):
        raise AssertionError("LLM must not be called for an escalated case")

def test_recommendation_agent_escalated_case_does_not_call_llm():
    recommendation_agent(APPLICANT, None, None, CaseStatus.NEEDS_HUMAN_REVIEW, llm=_ExplodingLLM())

def test_recommendation_agent_escalated_case_returns_refer():
    decision = recommendation_agent(
        APPLICANT, None, None, CaseStatus.NEEDS_HUMAN_REVIEW, llm=_ExplodingLLM()
    )

    assert decision.decision == "REFER"
```

## 2. Names

Pattern: `test_<unit>_<condition>_<expected>`. Domain words, not implementation words.

| Good | Why |
|---|---|
| `test_intake_agent_llm_leaves_dob_empty_lists_dob_as_missing` | condition and outcome |
| `test_intake_agent_llm_claims_missing_field_returns_empty_missing_fields` | states that code, not the LLM, decides |
| `test_case_record_agent_writes_other_section_raises_ownership_error` | names the guardrail |
| `test_enrichment_agent_dui_on_record_adds_dui_flag` | domain behaviour |
| `test_risk_scoring_agent_credit_bureau_timeout_propagates` | failure contract |
| `test_recommendation_agent_score_at_band_edge_0_35_returns_refer` | boundary + result |
| `test_orchestrator_missing_fields_skips_enrichment_and_risk` | routing rule |
| `test_tracing_llm_retry_writes_one_line_per_attempt` | tracing contract |

| Weak | Better |
|---|---|
| `test_intake_agent` | `test_intake_agent_messy_application_normalizes_field` |
| `test_case_record_works` | `test_case_record_new_record_starts_with_status_new` |
| `test_retry` | `test_with_retry_timeout_twice_then_success_returns_result` |

Rules of thumb: a name with "and" usually means two tests (exception: a routing rule that is
genuinely one behaviour). The name must stay true if the implementation is rewritten.
`pytest --collect-only -q` should read like the unit's specification.

## 3. Visible Arrange / Act / Assert

```python
def test_intake_agent_llm_leaves_dob_empty_lists_dob_as_missing(fake_llm):
    llm = fake_llm({"intake_agent": _normalized_applicant(date_of_birth=None)})

    applicant = intake_agent(RAW_APPLICATION, llm=llm)

    assert "date_of_birth" in applicant.missing_fields
```

Pure validation can be one line, with the Act inside the assert or `pytest.raises`:

```python
def test_vehicle_rating_safety_rating_six_raises_validation_error():
    with pytest.raises(ValidationError):
        VehicleRating(safety_rating=6, theft_risk="low")
```

If Arrange grows past ~5 lines, move it to a `_helper` or a fixture.

## 4. Fakes over mocks

| Kind | Purpose | In this project |
|---|---|---|
| **Fake** | deterministic stand-in with real behaviour | `FakeLLMClient`, in-memory `DataSources`, fake credit bureau backed by a dict |
| **Stub** | fixed return value | canned `Applicant` / `RiskAssessment` per agent |
| **Spy** | records calls for one assert | `FakeLLMClient.calls` (agent name, prompts, response model) |
| **Exploding fake** | proves a call never happens | `_ExplodingLLM` for REFER-without-LLM |
| **Failing fake** | simulates failure deterministically | credit bureau raising `TimeoutError` N times, then succeeding |

Spy example, one assert:
```python
def test_intake_agent_sends_raw_name_in_user_prompt(fake_llm):
    llm = fake_llm({"intake_agent": _normalized_applicant()})

    intake_agent(RAW_APPLICATION, llm=llm)

    assert "jane DOE" in llm.calls[0].user_prompt
```

Failing fake for retries, with no real waiting:
```python
class _FlakyCreditBureau:
    """Raises TimeoutError for the first `failures` calls, then returns a report."""
    def __init__(self, failures):
        self.failures = failures
        self.calls = 0

    def get_credit_report(self, license_number):
        self.calls += 1
        if self.calls <= self.failures:
            raise TimeoutError("credit bureau timed out")
        return {"credit_tier": "excellent"}

def test_with_retry_two_timeouts_then_success_returns_report():
    bureau = _FlakyCreditBureau(failures=2)

    report = with_retry(lambda: bureau.get_credit_report("TX-D1000005"), sleep=_no_sleep)

    assert report == {"credit_tier": "excellent"}
```

**Prove the fake reproduces the real problem:** when a test claims the retry fixes a timeout, add
a sanity test that the same fake fails without the retry.

Use `unittest.mock`/`patch` only for code that cannot accept injection.

## 5. Unit vs live tests

- Markers are registered in `pyproject.toml`, and `--strict-markers` makes typos fail.
- `live` = calls the real Foundry deployment (costs money). Live tests live in
  `tests/test_<module>_live.py`, functions are named `test_real_*`, and they skip with a clear
  reason when env vars are missing. Run them with `pytest -m live -v -rs`.
- Each agent gets **one** `test_real_*` twin that checks reasonable output from the real model:
  ranges and properties, never exact wording (e.g. `annual_mileage` within 5% of 12,000; clean
  driver `risk_score < 0.35`).
- Expensive live setup: `@pytest.fixture(scope="module")` so several checks share one API call.
- CI runs `pytest -m "not live"` only.

## 6. Strict xfail for known issues

```python
@pytest.mark.xfail(strict=True, reason="Model sometimes returns 'TX ' with a trailing space")
def test_real_intake_agent_license_state_has_no_whitespace(...): ...
```
The test asserts the **desired** behaviour. `strict=True` fails the suite once the bug is fixed,
so the marker gets removed.

## 7. Determinism and isolation

- No real sleeps: `failure_handling` takes an injectable `sleep` (tests pass `_no_sleep`), so the
  1 s / 2 s backoff costs nothing in unit tests.
- No real clock: inject time where durations or timestamps are asserted.
- Files: `tmp_path` for `CaseStore` and trace files; never write to the real `cases/` or `traces/`.
- Floats: `pytest.approx` for `risk_score`, `confidence` and `cost_usd`.
- Tests pass in any order. No module-level mutable state that tests change.

## 8. Edge-case checklist per unit

| Unit | Edges to cover |
|---|---|
| **CaseRecord** | owner writes own section; other agent's section raises; `status` not writable by agents; wrong type raises; escalate sets status + reason; save/load round trip |
| **intake_agent** | each field normalized (parametrized); missing value → listed in `missing_fields`; LLM's own `missing_fields` ignored; one LLM call; raw values in prompt; input dict not mutated |
| **enrichment_agent** | clean record → no flags; DUI → `dui` flag; multiple at-fault/claims → flags; unknown vehicle → `vehicle_rating is None`; unknown license → documented error |
| **risk_scoring_agent** | credit bureau called with the license number; credit tier copied to the result; score outside 0–1 rejected; timeout propagates (orchestrator escalates) |
| **recommendation_agent** | missing fields / no risk / NEEDS_HUMAN_REVIEW → REFER without LLM; band edges 0.35 and 0.70; LLM decision conflicting with the band → REFER; low confidence (< 0.5) → REFER |
| **orchestrator** | two-agent handoff; missing fields skip later steps; escalation keeps NEEDS_HUMAN_REVIEW; ordinary REFER ends COMPLETED; sections written through `write_section` |
| **tracing** | one line per step; required fields present; `tokens_used == tokens_in + tokens_out`; skipped steps traced as `skipped`; one line per retry attempt |
| **failure_handling** | temporary error retried; permanent error not retried; gives up after 3 attempts; backoff waits 1 s then 2 s (via injected sleep) |

Parametrize data-driven cases and **always pass `ids=`**.

**Guard the test data:** fast tests check `data/*.json` is valid (all applications present,
every license has sources and credit, records validate against the models).

## 9. File layout

```python
"""Unit tests for intake_agent (FakeLLMClient, no real API)."""
imports

RAW_APPLICATION = {...}            # CAPS module-level data
EXPECTED_FIELDS = [...]

def _normalized_applicant(**overrides): ...   # underscore helpers and fakes

# ---------- intake_agent: normalization ----------
def test_intake_agent_...(): ...

# ---------- intake_agent: missing-fields guardrail ----------
def test_intake_agent_...(): ...

# ---------- intake_agent: LLM wiring ----------
def test_intake_agent_...(): ...
```

`tests/conftest.py` holds shared fixtures: `fake_llm` (builds `FakeLLMClient` from responses and
optional usage), sample-data loaders, `tmp_path`-based stores. Docstring only there to explain
fixtures.

## Review checklist

Flag in any test diff:
1. More than one `assert` (suggest the split, with names).
2. A name missing the condition or expected outcome, or containing "works", "correct" or "test1".
3. No visible Arrange / Act / Assert separation in a multi-step test.
4. `patch()` where an injected fake would do.
5. A real Foundry call without `@pytest.mark.live`, or a live test not named `test_real_*`.
6. `skip` for a known bug; `xfail` without `strict=True` or a reason.
7. Real sleeps or time, shared mutable state, float `==`.
8. Missing edges from the section 8 checklist for that unit.
9. `parametrize` without `ids=`.
10. `if` / `for` in a test body.

## TDD loop with this standard

1. Pick the next behaviour from the section 8 checklist.
2. Write its name first. If you can't name it as `unit_condition_expected`, the behaviour is unclear.
3. Write Arrange / Act / one Assert. Run it and confirm it fails for the right reason (red); the
   user commits red.
4. Write the minimum code to pass (green). Run `pytest -m "not live"`.
5. Refactor; tests stay green.
6. When the unit is done, add its one `test_real_*` live twin and run `pytest -m live -v -rs`.
