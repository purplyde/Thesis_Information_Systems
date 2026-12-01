# API runs

The OpenAI runs that supplement the local experiment. All three are finished; the commands
below re-check the saved evidence offline and send no API requests unless stated.

| Run | Role in Chapter 4 | Folder under `runs/api_extension/` |
|---|---|---|
| [GPT-6.1 Terra, low reasoning](#terra-low-reasoning) | Commercial reference | `banking77_main_v1_terra_low_v1/` |
| [GPT-6.1 Terra, high reasoning](#terra-high-reasoning) | Exploratory extension | `banking77_main_v1_terra_high_v1/` |
| [GPT-6.1 Sol](#gpt-61-sol-pilot-only) | Pilot only, superseded by Terra | `banking77_main_v1_sol_v1/` |

## What all API runs share

The runners load only allowlisted definitions (prompts, schema, validators, journal) from
the archived frozen notebook and never run local inference or training. They reuse the
frozen semantic prompts, five demonstrations, the 20 validation pilot cases per condition,
the 4,067 test cases in frozen order, the 4,096-token output budget (reasoning included),
the 120-second deadline, standard tier, 30-minute explicit caching and the original scoring.

Each case gets exactly one first attempt. Failed or interrupted attempts keep their outcome
and are never resubmitted, and a lock prevents two runners on one extension. Raw requests,
provider payloads, returned model identities, usage and failures are saved in the run
folder. The key lives in the ignored `.env` as `OPENAI_API_KEY`.

Limits that apply to every API run: they were added after the local test results were
known, ran later from a Mac rather than the GPU server, and use an unpinned model alias, so
identical future outputs are not guaranteed. Provider compute and memory are unobserved.
Unknown usage is reported as unknown, not zero. The original protocol, notebook, local
results and local-only Chapter 4 exports
([archive](../results/archive/chapter4_local_only_banking77_main_v1/archive_manifest.json))
keep their original hashes.

## Terra, low reasoning

`gpt-6.1-terra` with `reasoning.effort="low"` replaced Sol as the reference on 2026-10-27,
the day after Terra's release and before any API test inference. The motivation is the
lower published token price for cost-sensitive routing, not expected accuracy. Decision and
scope: [config/terra_api_amendment.json](../config/terra_api_amendment.json). Prices
(USD per million tokens: $1 input, $0.05 cache read, $1.25 cache write, $5 output) are in
`config/terra_api_prices.json`.

| | Result |
|---|---|
| Pilot (2026-10-27) | 60 requests, all valid JSON; 19/20, 19/20, 17/20 correct ([report](../runs/api_extension/banking77_main_v1_terra_low_v1/PILOT_REPORT.md)) |
| Full run (finished 2026-10-28, 02:01 CET) | 12,201 first attempts: 12,197 responses, 4 HTTP failures ([report](../runs/api_extension/banking77_main_v1_terra_low_v1/EVALUATION_REPORT.md)) |
| Cost | USD 3.473454 before tax; billing of the 4 failed attempts unknown |
| Diagnosis | [False rejections and intent confusions](../results/chapter4/terra_low_diagnosis/REPORT.md) |

During the run, an external supervisor restarted the unchanged runner at the next
unsubmitted case after temporary HTTP 503 and 500 `server_error` responses (at least 60 s
wait, bounded restarts). Policy and events: `evaluation_recovery_policy.json`,
`evaluation_recovery_events.jsonl`, `evaluation_supervisor.log`.

Re-check offline:

```bash
ma_env/bin/python scripts/run_terra_api.py check
ma_env/bin/python scripts/review_terra_pilot.py
ma_env/bin/python scripts/audit_terra_evaluation.py
ma_env/bin/python scripts/export_chapter4_with_terra.py
```

`check` verifies frozen inputs, amendment and prices without network access. The pilot
review and the audit re-validate every saved request and response and recompute scores and
costs. The export rebuilds the combined [Chapter 4 results](../results/chapter4/chapter4_export_guide.md)
(33 profiles, 29 planned primary comparisons) and records its checks in
`export_verification.json`.

Commands that send paid requests (`pilot`, `evaluate`, `supervise_terra_evaluation.py`)
were used once each and are kept as evidence; re-running them only resumes unsubmitted
cases, which no longer exist.

## Terra, high reasoning

An exploratory sensitivity analysis requested after the low results: only
`reasoning.effort` changes from `low` to `high`, everything else is identical, which the
preparation step checked for all 12,261 prospective requests. Design:
[amendment](../config/terra_high_api_amendment.json) and
[analysis plan](../runs/api_extension/banking77_main_v1_terra_high_v1/ANALYSIS_PLAN.md)
(three paired accuracy comparisons, one per condition, Holm-adjusted as their own family).

| | Result |
|---|---|
| Pilot | 60 requests, all technical checks passed |
| Full run (2026-10-28, 15:06 to 20:47 CET) | 12,201 first attempts, 1 HTTP 503 ([report](../runs/api_extension/banking77_main_v1_terra_high_v1/EVALUATION_REPORT.md)) |
| Cost | USD 4.792697 before tax; billing of the failed attempt unknown |
| Low vs. high | No statistically distinguishable accuracy change after Holm adjustment ([paired analysis](../results/chapter4/terra_reasoning_comparison/REPORT.md)) |
| Diagnosis | [High-reasoning errors](../results/chapter4/terra_high_diagnosis/REPORT.md) |

Re-check offline:

```bash
ma_env/bin/python scripts/run_terra_high_api.py check
ma_env/bin/python scripts/prepare_terra_high.py --verify
ma_env/bin/python scripts/review_terra_high_pilot.py
ma_env/bin/python scripts/audit_terra_high_evaluation.py
ma_env/bin/python scripts/diagnose_terra_high.py
```

Because the comparison was motivated by observed results and ran later with an unpinned
alias, it is reported as exploratory. It does not isolate a causal effect of reasoning
effort.

## GPT-6.1 Sol (pilot only)

Sol was the planned commercial reference and is listed as unresolved in the frozen
protocol. Its 60-request pilot ran on 2026-10-26; Terra replaced it before any test
inference, so there is no Sol evaluation. The runner (`scripts/run_sol_api.py`), its prices
(`config/sol_api_prices.json`) and the saved pilot stay unchanged as provenance. Frozen
artifacts keep their Sol names; do not rename them to Terra.

```bash
ma_env/bin/python scripts/run_sol_api.py check
```
