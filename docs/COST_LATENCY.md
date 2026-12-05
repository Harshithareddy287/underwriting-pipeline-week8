# Cost and latency analysis

Data: one real run of all 8 mock applications (`underwriting run --all`, then `underwriting analyze --all`),
on 2026-12-04. Prices: provider list prices in `config/pricing.json` (USD per 1M tokens: claude-sonnet-5
$2/$10, claude-opus-5-5-fast $8/$40, gpt-6-sol fallback $2/$10). Azure billing may differ slightly.

## How it is calculated

- Cost per step = tokens_in / 1M × input price + tokens_out / 1M × output price, written as `cost_usd` on
  every trace line. The credit check makes no LLM call, so it costs 0.
- Case latency = the sum of step `duration_ms` (the credit check time is not counted twice).
- `underwriting analyze` aggregates the trace files: per case, per step, overall, the real-time check,
  projections and throughput.

## Results (8 applications)

| Metric | Value |
|---|---|
| Average cost per application | $0.0260 (min $0.0045 for APP-006, max $0.0371 for APP-007) |
| Average latency | 4.57 s (min 1.64 s, max 6.46 s) |
| Cost for 1,000 / 100,000 applications | $26.02 / $2,602 |
| Sequential throughput | 788 applications per hour |
| Over the 5 s real-time target | 3 of 8 (APP-002 5.8 s, APP-003 6.0 s, APP-007 6.5 s) |

Per step (averages over the steps that ran):

| Step | Model | Avg ms | Share of time | Avg cost | Share of cost |
|---|---|---|---|---|---|
| intake | claude-sonnet-5 | 2008 | 43.9% | $0.0048 | 18.6% |
| enrichment | claude-sonnet-5 | 985 | 18.9% | $0.0015 | 5.0% |
| credit_check | mock bureau (no LLM) | 0 | 0.0% | $0 | 0.0% |
| risk_scoring | claude-opus-5-5-fast | 898 | 17.2% | $0.0118 | 39.7% |
| recommendation | claude-opus-5-5-fast | 915 | 20.0% | $0.0096 | 36.8% |

## What the numbers show

- Cost and time come from different steps. The two Opus fast steps are 76.5% of the cost but only 37% of
  the time; intake (Sonnet) is the slowest step (44% of the time) because its prompt is large (about
  1,500 input tokens, including the output schema).
- Output tokens drive cost and latency. DENY and REFER cases write longer rationales (830–900 output
  tokens), so they are the slowest and most expensive.
- Escalating early is cheap. APP-006 (missing fields) skips enrichment, the credit check and risk scoring,
  and costs 83% less than average ($0.0045, 1.6 s).
- The mock credit bureau takes about 0 ms; a real bureau API would add network latency to every case.

## Real-time vs batch

**Real-time** (an applicant waits for a quote, target under 5 s):

- The average (4.57 s) meets the target, but 37.5% of cases do not, and the worst is 6.5 s. Retries in
  branch 10 (1 s, then 2 s waits) add more in the failure case.
- To make real-time reliable: shorten the intake prompt or use a smaller, faster model for intake; run
  enrichment and the credit check in parallel (both only need the applicant); cache the fixed system
  prompts; and cap rationale length.
- Opus fast mode is chosen for speed: it costs twice the standard Opus rate for up to 2.5× faster output.
- Retries add wait time that total_ms does not include (trace durations cover the steps only). In the failure demo,
  APP-004 shows 2.4 s of step time but took about 5.4 s in real time, because of the 1 s and 2 s waits.

**Batch** (overnight renewals, bulk re-scoring, back-office queues):

- No one is waiting, so latency doesn't matter; throughput and cost do.
- Sequential: 788 applications per hour. With 10 concurrent workers (within rate limits), about 7,900 per
  hour.
- Using provider batch APIs and standard (not fast) Opus: Sonnet 5 batch $1/$5 and Opus 5.5 batch $2/$10
  per 1M tokens. Re-pricing the measured average tokens gives about $0.0085 per application, roughly
  67% cheaper ($850 instead of $2,602 per 100,000).

**Recommendation:** use a hybrid. Run real-time for online quotes, with the speed fixes above, and accept
that complex cases may take about 6 s or be referred. Run renewals and bulk work as batch jobs on standard
models and batch pricing. Escalated cases go to a human either way, and they are the cheapest path.

## Limitations

- 8 mock applications and a single run, so these are indicative numbers, not production statistics.
- Mock data sources and credit bureau (about 0 ms); real APIs add latency.
- List prices; Azure invoices may differ slightly. The batch figures are estimates from measured tokens.
- total_ms excludes retry waits.
