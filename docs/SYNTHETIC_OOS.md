# Synthetic banking OOS evaluation

This extension runs the study's configurations on the 98 human-approved queries in
[`data/synthetic_banking_oos_v4/`](../data/synthetic_banking_oos_v4/README.md). They are
banking-related requests that no supported intent covers, so the correct answer is
`None_of_the_above`. The frozen test set has only 24 such queries; this set adds 98.
The frozen study, its results and the Terra runs are not modified. The new results
are reported beside them, never merged into them.

**Status:** complete. All 36 configurations (30 local, 3 Terra low, 3 Terra high) ran on all
98 queries. The runs are in `runs/synthetic_oos/banking77_main_v1_synthetic_banking_oos_v4/`
and the tables in `results/chapter4/synthetic_banking_oos_v4/`.

The main notebook runs this extension as `study.synthetic_oos()`; the commands below do the same from a terminal.

## What runs

| Stage | Where | Configurations | Requests |
|---|---|---|---|
| `local` | University GPU server | 9 local models x 3 conditions, 3 encoder seeds | 2,940 |
| `terra_low` | Any machine with the OpenAI key | Terra, low reasoning, 3 conditions | 294 |
| `terra_high` | Any machine with the OpenAI key | Terra, high reasoning, 3 conditions | 294 |

Sol is not included because its main evaluation was never run.

All stages use the frozen prompts, few-shot examples, output grammar, response
validator, scorer and `run_condition()`. Each case gets one first attempt with no
retries, and a failure counts as a result. Cases are ordered with the same seeded
shuffle (42) as the frozen test.

## Commands

From the repository root:

```bash
ma_env/bin/python scripts/run_synthetic_oos.py check
ma_env/bin/python -m unittest tests.test_synthetic_oos_runner
```

Both are offline. `check` verifies the frozen protocol, the frozen code in `chapter4_frozen.py`, the review
file's checksums and every API request, then prints request counts and an API cost
estimate. It writes nothing.

On the university server, after restoring the environment, backends and encoder
weights as described in [RESTORE.md](RESTORE.md):

```bash
ma_env/bin/python scripts/run_synthetic_oos.py local
```

This loads the frozen code from `chapter4_frozen.py` exactly as
`scripts/run_frozen_evaluation.py` does and calls `verify_frozen()` before and after.
That check covers the protocol, `config/local.json` (including paths and hardware), the
frozen code, splits, prompts, encoder weights, Python packages and the llama.cpp build.
If anything differs from the original run, the script stops before sending a request.

The API stages need a recorded release first, because they cost money (estimated about
USD 0.08 for low and 0.12 for high, before tax):

```bash
ma_env/bin/python scripts/run_synthetic_oos.py terra_low
ma_env/bin/python scripts/run_synthetic_oos.py terra_high
```

They reuse the completed Terra-low and Terra-high adapters and refuse to run if their
settings differ from those runs. No new pilot is run: the requests have exactly the same
form as the reviewed parent pilots, and a test checks that they match recorded requests.

After any stage:

```bash
ma_env/bin/python scripts/run_synthetic_oos.py analyse
```

## Where results go

- Records: `runs/synthetic_oos/banking77_main_v1_synthetic_banking_oos_v4/<group>/<configuration>/`,
  with a `manifest.json` per group. A group refuses to resume if its inputs, settings or
  machine changed.
- Tables: `results/chapter4/synthetic_banking_oos_v4/`
  - `oos_rejection.csv`: per configuration, the share answered `None_of_the_above` with a
    95% exact interval. Invalid responses count as failures. The same configuration's
    result on the 24 frozen banking OOS queries is shown beside it.
  - `supported_assignments.csv`: each case where a model picked a supported intent, next to
    the intent proposed as closest.
  - `invalid_responses.csv`: failures by category.

## Limits

- The queries were written by Claude Opus 5.5, which is not one of the evaluated models.
  Claude revised them over several rounds based on the author's feedback. Two rounds followed
  feedback that the author developed together with ChatGPT.
- One human reviewer approved them. 2 of 100 candidates were rejected and are excluded,
  not replaced.
- Every query is out of scope, so false rejection is not measured here.
