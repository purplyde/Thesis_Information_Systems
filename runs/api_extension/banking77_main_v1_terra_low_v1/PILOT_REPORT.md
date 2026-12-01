# Terra low validation pilot

Reviewed 2026-10-27T19:26:14.752808+00:00. Model `gpt-6.1-terra`, reasoning `low`.

Technical review passed: **True**.

| Condition | Completed | Valid | Correct | Median seconds | p95 seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| api:zs_enforced | 20/20 | 20/20 | 19/20 | 1.738 | 2.976 |
| api:five_enforced | 20/20 | 20/20 | 19/20 | 1.396 | 2.455 |
| api:zs_prompt_only | 20/20 | 20/20 | 17/20 | 1.357 | 2.612 |

Known calculated pilot cost before tax: **USD 0.020997**.

Each condition uses the same 20 validation queries (12 supported, 8 OOS). Correctness includes both scopes; these small pilot results are not test-set estimates. No prompts/settings/cases were changed based on correctness.

Raw requests and responses are in `pilot/`; `pilot_execution.log` records execution. The immutable manifest/checksum and archived runner identify the environment, settings, prices and original study inputs. `technical_review_evidence.json` includes a request cost ledger; `technical_review.json` records the reviewed checks. The review is reproducible with `ma_env/bin/python scripts/review_terra_pilot.py`.

**Final evaluation remains on hold. No final test requests are authorized by this pilot.**
