# Terra high versus low: exploratory analysis plan

Recorded 2026-10-28, before any Terra-high requests, after inspecting completed
local and Terra-low test results and the descriptive low-error diagnosis.
This is a prospective plan for an exploratory extension, not a preregistration
of the original study. User launch authorization is pending.

## Question and comparison

Does changing `gpt-6.1-terra` from `reasoning.effort=low` to `high` change
supported-intent accuracy, rejection balance, latency or expenditure under the
same frozen task and execution limits?

Baseline: `banking77_main_v1_terra_low_v1`. New extension:
`banking77_main_v1_terra_high_v1`. High does not replace low, retire any result,
or modify the original 29 primary comparisons. No Sol evaluation is planned here.

Use the same 20 validation cases under the three original conditions for a
60-request technical pilot. Review full prompt delivery, schema enforcement,
termination, logging, token accounting and access. Do not select settings from
pilot accuracy or target the diagnosed test mistakes. If a technical check fails,
retain evidence and inspect before any final test. A change to limits/settings
would require a separately documented design decision, not a silent repair.

After authorization and successful technical review, use all 4,067 frozen test
cases in the original order for each of the three conditions: 12,201 first
attempts. Conditions are zero-shot enforced, five-example enforced and zero-shot
prompt-only. Keep the same five demonstrations, schema, endpoint, model alias,
4,096 total output-token budget (including reasoning), 120-second deadline,
service tier, caching and standard prices. No prompt, label or scoring changes.

## Primary exploratory family

Three paired comparisons of high minus low in **supported-intent accuracy**,
one for each condition, on all 3,080 supported queries. Invalid/HTTP/timeout/
refusal/truncated/interrupted outcomes remain unsuccessful; no complete-case
filtering or retry. Use the same exact two-sided McNemar calculation as the
frozen notebook and Holm adjustment across these **three** tests, separately
from the original 29-comparison family. Report correct/incorrect discordant
counts, absolute accuracies and percentage-point differences.

For paired accuracy-difference intervals, reuse the frozen stratified bootstrap:
2,000 resamples, seed 42, sampling within the 77 reference intents; use the same
resampled IDs for high and low. Report pointwise 95% percentile intervals.
Do not treat pointwise intervals as simultaneous inference or choose a different
family after seeing high results.

## Secondary descriptive outcomes

- Macro-F1 and false-rejection differences with paired bootstrap intervals,
  using the original metric functions. Fallback/invalid handling stays frozen.
- OOS correct rejections, incorrect supported assignments and technical failures
  on all 987 OOS cases, separately for banking (24), unrelated (955), uncertain
  (8) and pooled. Preserve all denominators. Use original exact binomial intervals
  for absolute rejection proportions. Banking evidence remains sparse.
- Error transitions: false rejection -> correct, wrong supported intent ->
  correct, correct -> rejection/misrouting/failure, plus persistent errors.
  Per-class and diagnosed-case comparisons are descriptive, with no extra
  unadjusted significance claims or test-based tuning.
- Provider-reported reasoning tokens, total output tokens (including reasoning),
  prompt/cache tokens, status, truncation, refusals, timeouts and HTTP failures.
  Report missing usage as unknown and do not double-count reasoning tokens.
- Original latency definitions, medians/p95 and deadline-aware outcomes by scope;
  separate successful-response timing from all attempts. Pilot/test expenditure
  is separate, known usage-based totals are before tax, unknown bills stay null.
  Never extrapolate API costs as total bank operating costs.

## Preservation and reporting

Raw requests, submissions, responses, returned-model fields and usage stay in
this extension. Freeze manifest/checksum, adapter source, config, source hashes,
environment, client, authorization, logs, recovery policy, pilot review, full
audit, independent metric checks, cost ledger and final checksum inventory as
for low. No failed attempt is retried. Scheduling-only recovery uses the same
bounded policy as low: 60/120-second waits for new HTTP 503 or confirmed HTTP 500
`server_error`, at most three consecutive service stops without a success and
10 worker launches per supervisor session; other errors stop for inspection.

Export the comparison to `results/chapter4/terra_reasoning_comparison/`, retaining
the current combined local-plus-low exports. Keep every condition regardless of
the result. New qualitative judgments require human review and are not generated
as completed human tags by an automated script.

## Interpretation limits

The low run already happened and high is chosen after seeing test results.
Queries have therefore informed the extension's motivation. The same unpinned
API alias can change, and execution dates/provider load and stochastic behavior
are not randomized or replicated. This is an observed paired configuration
comparison under fixed constraints; it cannot establish an isolated causal
effect of internal reasoning. More reasoning may consume the fixed token/time
budget. Equal effort labels across GPT-OSS and Terra do not imply equal compute.

The descriptive diagnosis of low is preserved in
`results/chapter4/terra_low_diagnosis/REPORT.md`. Do not use it to alter prompts,
definitions, demonstrations or case selection for this comparison.
