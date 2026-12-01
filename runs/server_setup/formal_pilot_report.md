# Formal validation pilot

Twenty distinct validation queries per profile. Repeated conditions are paired requests, not independent examples. No final test inference or commercial API calls.

| Profile | Requests | Valid | Correct | Technical checks |
|---|---:|---:|---:|---|
| encoder_42:encoder | 20 | 20 | 18 | pass |
| llama32:zs_enforced | 20 | 20 | 9 | pass |
| llama32:five_enforced | 20 | 20 | 10 | pass |
| llama32:zs_prompt_only | 20 | 14 | 6 | pass |
| gptoss:zs_enforced | 20 | 20 | 19 | pass |
| gptoss:five_enforced | 20 | 20 | 18 | pass |
| gptoss:zs_prompt_only | 20 | 20 | 19 | pass |
| ministral3:zs_enforced | 20 | 20 | 16 | pass |
| ministral3:five_enforced | 20 | 20 | 15 | pass |
| ministral3:zs_prompt_only | 20 | 0 | 0 | pass |
| phi4:zs_enforced | 20 | 20 | 16 | pass |
| phi4:five_enforced | 20 | 20 | 17 | pass |
| phi4:zs_prompt_only | 20 | 0 | 0 | pass |
| magistral:zs_enforced | 20 | 20 | 17 | pass |
| magistral:five_enforced | 20 | 20 | 18 | pass |
| magistral:zs_prompt_only | 20 | 20 | 17 | pass |
| qwen38:zs_enforced | 20 | 20 | 19 | pass |
| qwen38:five_enforced | 20 | 20 | 18 | pass |
| qwen38:zs_prompt_only | 20 | 20 | 19 | pass |
| muse:zs_enforced | 20 | 20 | 19 | pass |
| muse:five_enforced | 20 | 20 | 18 | pass |
| muse:zs_prompt_only | 20 | 20 | 19 | pass |
| exaone4:zs_enforced | 20 | 20 | 18 | pass |
| exaone4:five_enforced | 20 | 20 | 19 | pass |
| exaone4:zs_prompt_only | 20 | 14 | 12 | pass |
| scout:zs_enforced | 20 | 20 | 19 | pass |
| scout:five_enforced | 20 | 20 | 19 | pass |
| scout:zs_prompt_only | 20 | 20 | 19 | pass |

Pending profiles: 0.

Incorrect classifications and prompt-only contract failures are preserved outcomes. No accuracy-based prompt tuning or model exclusion.

Protocol freeze remains pending: finish all technical pilots, verify current settings against archived fingerprints, document shared resource scope, and resolve artifact caching for final evaluation. Banking OOS test evidence remains sparse (24 queries); no final evaluation performed.
