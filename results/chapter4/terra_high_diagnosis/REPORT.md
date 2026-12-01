# Terra high diagnosis

Offline descriptive analysis of the completed 2026-10-28 run.

All 12,201 high first attempts were checked against the frozen prompts, cases, settings, validator and scoring. The completed audit independently confirms the metrics. One HTTP 503 is preserved, in prompt-only; its usage/cost is unknown. No inference, retries, prompt/label edits or human-review completion occurred.

| Condition | Correct / 3,080 | False rejections | Wrong intent | Technical failures | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| zs_enforced | 2515 | 251 | 314 | 0 | 81.66% |
| five_enforced | 2530 | 246 | 304 | 0 | 82.14% |
| zs_prompt_only | 2434 | 346 | 299 | 1 | 79.03% |

## Did high improve on low?

| Condition | Accuracy change, percentage points | Pointwise paired 95% CI | Corrected / lost correct | Holm p |
| --- | ---: | --- | --- | ---: |
| zs_enforced | +0.292 | [-0.325, +0.909] | 51 / 42 | 1.0000 |
| five_enforced | -0.162 | [-0.877, +0.519] | 55 / 60 | 1.0000 |
| zs_prompt_only | +0.097 | [-0.519, +0.747] | 52 / 49 | 1.0000 |

0/3 accuracy comparisons reject at 0.05 after Holm adjustment across the three planned exploratory accuracy tests. Small observed differences do not establish equivalence or prove reasoning has no effect. The original 29-test family is unchanged. Paired intervals use the frozen 2,000-resample, seed-42, reference-intent-stratified bootstrap; intervals are pointwise, not simultaneous.

## Persistent errors

- `verify_source_of_funds`: 20/40 supported queries falsely rejected in five-example enforced.
- `cancel_transfer`: 19/40 supported queries falsely rejected in five-example enforced.
- `direct_debit_payment_not_recognised`: 12/40 supported queries falsely rejected in five-example enforced.
- `card_payment_not_recognised`: 11/40 supported queries falsely rejected in five-example enforced.
- `beneficiary_not_allowed`: 10/40 supported queries falsely rejected in five-example enforced.

Most frequent wrong-supported-intent confusions in five-example enforced:

- `beneficiary_not_allowed` -> `failed_transfer`: 20 cases.
- `top_up_by_bank_transfer_charge` -> `transfer_fee_charged`: 13 cases.
- `declined_transfer` -> `declined_card_payment`: 10 cases.
- `card_about_to_expire` -> `order_physical_card`: 8 cases.
- `direct_debit_payment_not_recognised` -> `card_payment_not_recognised`: 8 cases.

Illustrative rejections use exactly the low-diagnosis selection rule: two lowest sample IDs in each of the five most-rejected classes per condition. They are not a prevalence sample or completed human review. `previous_low_examples_followup.csv` separately follows all 30 earlier low illustrations without reselecting them. Of those fixed condition-case illustrations, 0 become correct, 30 remain false rejections. Ambiguous wording and narrow written definitions remain hypotheses, not evidence of mislabelled references.

## Comparison with GPT-OSS medium

- zs_enforced: GPT-OSS has 141 more correct supported answers net; 146/213 cases correct only for GPT-OSS are high false rejections.
- five_enforced: GPT-OSS has 136 more correct supported answers net; 151/215 cases correct only for GPT-OSS are high false rejections.
- zs_prompt_only: GPT-OSS has 236 more correct supported answers net; 225/304 cases correct only for GPT-OSS are high false rejections.

GPT-OSS used its native medium reasoning. Effort labels do not equate computational budgets across models. These paired counts against GPT-OSS are descriptive and do not add tests to the original primary family.

## Tokens, latency and expenditure

Known test expenditure is **USD 4.792697 high** versus **USD 3.473454 low** before tax (38.0% higher known expenditure). One high and four low attempts have unknown usage; these are incomplete known-cost totals, not reconciled invoice totals. Pilots are excluded. Reasoning tokens are already included in output. High reports 335,777 reasoning tokens on usage-known requests versus 76,056 for low (4.41 times as many). More reported reasoning did occur, without a clear accuracy improvement in these runs.

| Condition | Low median latency, supported seconds | High median latency, supported seconds |
| --- | ---: | ---: |
| zs_enforced | 1.385 | 1.537 |
| five_enforced | 1.230 | 1.453 |
| zs_prompt_only | 1.251 | 1.438 |

Reported reasoning token summaries are in `reported_reasoning_by_outcome.csv`; cross-effort token totals and observed maximum output lengths are in `../terra_reasoning_comparison/cost_and_tokens.csv`. Token reports do not expose internal reasoning. Timing describes different sequential API executions, not controlled throughput.

## Interpretation and files

The observed high-minus-low differences are small. This experiment does not show a clear accuracy gain from high under the frozen configuration, and it does not establish equivalent models or label errors. The extension was chosen after inspecting low test results; alias/date/provider/stochastic effects remain possible. Banking OOS has only 24 cases. All labels, prompts and original runs remain unchanged.

- `summary.csv`: error accounting and reported reasoning counts.
- `per_class_errors.csv`, `confusion_pairs.csv`: class counts and valid wrong predictions.
- `illustrative_rejections.csv`: deterministic examples, not human adjudication.
- `paired_gptoss.csv`, `condition_changes.csv`: matched GPT-OSS and within-high condition changes.
- `reported_reasoning_by_outcome.csv`: provider-reported reasoning by scope/outcome.
- `low_high_summary.csv`, `low_high_error_transitions.csv`, `previous_low_examples_followup.csv`: descriptive low/high comparison.
- `diagnosis.json`, `diagnosis_execution.log`: sources, hashes and offline verification.

Formal paired tables and provenance: `../terra_reasoning_comparison/`. Reproduce all exports offline:

```bash
ma_env/bin/python scripts/diagnose_terra_high.py
```
