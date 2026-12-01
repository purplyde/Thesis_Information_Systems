# Completed Terra low evaluation

Last test attempt ended **2026-10-28 02:01:05 CET**. Worker exited successfully.

**12,201 / 12,201 first attempts recorded** with no missing, extra, duplicate or reordered cases. Provider completed 12,197 responses; 4 HTTP failures remain scored outcomes. No failed case was retried.

| Condition | In-scope accuracy | Macro-F1 | False rejection | Pooled OOS recall | Valid / all cases |
| --- | ---: | ---: | ---: | ---: | ---: |
| api:zs_enforced | 81.36% | 84.12% | 8.21% | 99.70% | 4066/4067 |
| api:five_enforced | 82.31% | 84.99% | 8.05% | 99.80% | 4065/4067 |
| api:zs_prompt_only | 78.93% | 82.94% | 11.53% | 99.80% | 4066/4067 |

These are descriptive test results, using the original frozen metric definitions. Comparative bootstrap intervals and paired tests against the local models are the next analysis step. Each condition has 3,080 supported and 987 OOS cases; banking OOS has only 24 cases.

**Known usage-based test cost: USD 3.473454 before tax.** 4 attempts returned no usage, so their cost is unknown and the complete invoice total is not established. Pilot expenditure is separate. Reasoning tokens are already included in output.

Three HTTP 503s and one HTTP 500 were preserved. The documented supervisor changed scheduling only; model, reasoning, prompts, schema, cases, token budget, deadline and scoring remained unchanged. Recovery waits affect elapsed run duration, not the original per-attempt latency definitions.

`evaluation_completion.json` contains verification evidence, metrics, domain-specific OOS counts, token totals, raw-journal checksums and the four errors. `evaluation_request_ledger.jsonl` contains per-attempt usage-derived costs with unknown values left null. Raw requests/responses remain under `test/`.

Reproduce this audit offline from the repository root:

```bash
ma_env/bin/python scripts/audit_terra_evaluation.py
```

**The original local results and Chapter 4 exports remain unchanged.** Next: create a separately documented combined analysis including Terra, preserving those original exports.
