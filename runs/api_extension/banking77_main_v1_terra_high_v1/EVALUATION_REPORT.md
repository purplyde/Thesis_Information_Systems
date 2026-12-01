# Completed Terra high evaluation

Last test attempt ended **2026-10-28 20:47:24 CET**. Worker exited successfully.

**12,201 / 12,201 first attempts recorded** with no missing, extra, duplicate or reordered cases. Provider completed 12,200 responses; 1 HTTP failures remain scored outcomes. No failed case was retried.

| Condition | In-scope accuracy | Macro-F1 | False rejection | Pooled OOS recall | Valid / all cases |
| --- | ---: | ---: | ---: | ---: | ---: |
| api:zs_enforced | 81.66% | 84.30% | 8.15% | 99.80% | 4067/4067 |
| api:five_enforced | 82.14% | 84.75% | 7.99% | 99.80% | 4067/4067 |
| api:zs_prompt_only | 79.03% | 82.90% | 11.23% | 99.90% | 4066/4067 |

These are descriptive test results, using the original frozen metric definitions. Paired low-versus-high comparisons follow the separately recorded exploratory analysis plan. Each condition has 3,080 supported and 987 OOS cases; banking OOS has only 24 cases.

**Known usage-based test cost: USD 4.792697 before tax.** 1 attempts returned no usage, so their cost is unknown and the complete invoice total is not established. Pilot expenditure is separate. Reasoning tokens are already included in output.

1 HTTP failures were preserved. The documented supervisor changed scheduling only; model, reasoning, prompts, schema, cases, token budget, deadline and scoring remained unchanged. Recovery waits affect elapsed run duration, not the original per-attempt latency definitions.

`evaluation_completion.json` contains verification evidence, metrics, domain-specific OOS counts, token totals, raw-journal checksums and any HTTP errors. `evaluation_request_ledger.jsonl` contains per-attempt usage-derived costs with unknown values left null. Raw requests/responses remain under `test/`.

Reproduce this audit offline from the repository root:

```bash
ma_env/bin/python scripts/audit_terra_high_evaluation.py
```

**All original local and Terra-low predictions and exports are preserved.** Next: export the paired exploratory low-versus-high analysis to results/chapter4/terra_reasoning_comparison/.
