# Terra high validation pilot

Reviewed 2026-10-28T14:05:44.812597+00:00. Model `gpt-6.1-terra`, reasoning `high`.

Technical review passed: **True**.

| Condition | Completed | Valid | Correct | Median seconds | p95 seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| api:zs_enforced | 20/20 | 20/20 | 19/20 | 1.819 | 5.003 |
| api:five_enforced | 20/20 | 20/20 | 17/20 | 1.636 | 3.932 |
| api:zs_prompt_only | 20/20 | 20/20 | 18/20 | 1.311 | 3.564 |

Known calculated pilot cost before tax: **USD 0.029772**.

Each condition uses the same 20 validation queries (12 supported, 8 OOS). Correctness includes both scopes; these small pilot results are not test-set estimates. No prompts/settings/cases were changed based on correctness.

Raw requests and responses are in `pilot/`; `pilot_execution.log` records execution. The immutable manifest/checksum and archived runner identify the environment, settings, prices and original study inputs. `technical_review_evidence.json` includes a request cost ledger; `technical_review.json` records the reviewed checks. The review is reproducible with `ma_env/bin/python scripts/review_terra_high_pilot.py`.

**This technical review does not authorize test requests. Final execution requires the user release and a passed review.**
