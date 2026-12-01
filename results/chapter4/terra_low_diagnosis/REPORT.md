# Why Terra low lost accuracy

Offline descriptive diagnosis, 2026-10-28. No new model requests, label edits,
prompt changes, case exclusions or completed human-review annotations.
All 12,201 Terra request bodies, case identities, validation flags and scores
were checked against the frozen inputs and adapter. They agree. No timeouts,
refusals or output truncation were recorded. All completed responses identify
`gpt-6.1-terra`. Four HTTP failures are retained.

## Error accounting

Each condition has 3,080 supported queries. A false rejection is a valid
`None_of_the_above` output for a query with a supported reference intent.

| Condition | Correct | False rejections | Wrong supported intent | Technical failures | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero-shot enforced | 2,506 | 253 | 321 | 0 | 81.36% |
| Five-example enforced | 2,535 | 248 | 295 | 2 | 82.31% |
| Zero-shot prompt-only | 2,431 | 355 | 293 | 1 | 78.93% |

For five-example enforced, GPT-OSS medium had 2,666 correct answers, 33 false
rejections and 381 wrong supported intents. Terra made fewer wrong-intent
assignments but many more false rejections. On matched queries, GPT-OSS was
correct and Terra wrong on 206 cases; Terra was correct and GPT-OSS wrong on 75.
Of the 206 losses, **148 were false rejections**, 56 wrong-intent assignments and
two HTTP failures. The net accuracy deficit is 131/3,080 = 4.25 percentage points.
Even changing both HTTP failures to correct answers could recover only 0.065
percentage points. Transport errors do not explain the deficit.

Terra's very high pooled OOS rejection (985/987 in five-example enforced) is
consistent with this conservative routing pattern. This is a descriptive
tradeoff, not evidence that rejection can be changed without affecting accuracy.

## Where the errors occur

In five-example enforced, the most falsely rejected reference classes include
`cancel_transfer` (21/40), `verify_source_of_funds` (19/40),
`beneficiary_not_allowed` (12/40), and
`direct_debit_payment_not_recognised` (12/40).

Examples selected by the deterministic rule in `illustrative_rejections.csv`:

- `banking77_test_00682`: “Can I cancel my transaction?” Reference:
  `cancel_transfer`; Terra: `None_of_the_above`. The written definition is
  specifically about a money transfer, while this query does not specify one.
- `banking77_test_02002`: “Where are my funds being sourced from?” Reference:
  `verify_source_of_funds`; Terra: `None_of_the_above`. The written definition
  emphasizes providing verification evidence, which this wording does not state.
- `banking77_test_02165`: a request to buy crypto when the app will not allow it.
  Reference: `beneficiary_not_allowed`; Terra: `None_of_the_above`. The supplied
  intent definition discusses a disallowed transfer beneficiary, not crypto access.

These illustrate **possible mismatch between broad dataset class membership
and a narrower reading of the supplied definitions**. They do not establish
that the reference labels are wrong. No labels or definitions were changed.
This inference needs human adjudication before being treated as a qualitative
finding; the illustrative sample is not a population prevalence estimate.

Wrong-intent confusions also recur: in five-example enforced,
`beneficiary_not_allowed` -> `failed_transfer` occurs 18 times;
`top_up_by_bank_transfer_charge` -> `transfer_fee_charged` 11 times;
`declined_transfer` -> `declined_card_payment` 10 times. The complete counts are
in `confusion_pairs.csv` and `per_class_errors.csv`.

Five examples improve supported accuracy by only 29 net cases over zero-shot
enforced: 69 corrected answers and 40 lost correct answers. There are 207
supported queries rejected under both enforced conditions. The five frozen
demonstrations are shared across all models, not five examples per class.

## Reasoning does not yet explain the gap

Saved GPT-OSS prompts explicitly say `Reasoning: medium`, and all 12,201 saved
GPT-OSS responses have nonempty `reasoning_content`. Terra requests explicitly
set `reasoning.effort=low`.

In five-example enforced, Terra reports zero reasoning tokens on 3,600/4,065
usage-known attempts (88.56%). However, **202/248 false rejections have positive
reported reasoning tokens**, while 2,381/2,535 correct supported answers report
zero. More reasoning on difficult queries is an alternative explanation for
this association. Neither these counts nor the content field proves how a
model internally reasons, and no reasoning text is needed for this analysis.

It would therefore be incorrect to conclude that Terra failed because it did
not reason, or that high reasoning must fix these cases. A held supplementary
high run tests the observed configuration difference under the same limits.
Extra reasoning may improve intent distinctions, reinforce conservative
rejections, or consume the output/time budget. Its direction is unknown.

## What “lower than expected” means here

The 19/20 Terra pilot result pooled 12 supported and eight OOS cases. Supported
accuracy there was 11/12, not 19/20. That tiny technical validation pilot was not
designed to predict full-test performance. No external task-specific performance
target for Terra was established before the run. DeBERTa also received supervised
training, unlike the prompted generative models; its advantage does not isolate
model size or generic capability.

The supported conclusion is: **under the frozen prompt and limits, Terra low
largely lost to GPT-OSS medium through additional false rejections, alongside
recurrent intent confusions. Delivery/scoring failures do not explain the gap.
The contribution of reasoning effort remains unmeasured.**

Reproduce offline:

```bash
ma_env/bin/python scripts/diagnose_terra_low.py
```

`diagnosis.json` records source hashes and validation counts. CSVs hold the full
accounting, per-class counts, confusions, paired GPT-OSS results, condition changes,
reported reasoning-token summaries and deterministically chosen illustrations.
This report is an analyst interpretation, not a completed human error review.
