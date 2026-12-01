# Study history

How the study was built and run, in order, with where the evidence for each step is saved.
For running the project now, see the [README](../README.md). The full working notes of
each step are in the Git history of this file and of the former `docs/VALIDATION.md`.

## Timeline

| Step | Outcome | Evidence |
|---|---|---|
| Implementation checks (macOS) | Dataset counts, validators, metrics, statistics, interruption recovery, deadlines and prompt caching verified on constructed cases; no empirical results | `tests/`, this file's Git history |
| Server smoke tests | All nine local models answered nine development requests each; all 48 final enforced requests passed the output validator. DeBERTa passed GPU inference and one training step | `runs/development_smoke/` ([summary](../runs/development_smoke/all_models.md)) |
| Out-of-scope annotation | 1,100 candidates: Claude Opus 5.5 proposed the judgments, the author reviewed every entry with the proposals visible and changed 12 judgments (4 scope, 8 domain). The reasoning level was set to medium in Claude Code. The records could not capture this setting, so the author reported it on 2026-11-28. 100 validation and 987 test OOS cases kept, 13 test cases excluded, 24 kept test cases banking-related | `data/annotation/` (with `annotation_provenance.json`) |
| Intent definitions | Author-approved review | [definition review](../runs/server_setup/definition_review.md) |
| Encoder training | LR 2e-5, four epochs; seeds 13, 42, 2026 with validation macro-F1 0.9289, 0.9329, 0.9331 | `runs/training/` |
| Formal pilot | 20 validation cases per configuration; two defects found and fixed before the freeze (below) | `runs/pilot/`, [pilot report](../runs/server_setup/formal_pilot_report.md) |
| Readiness audit | All 28 local pilot fingerprints and three encoder thresholds match the configuration | [readiness review](../config/readiness_review.md) |
| Protocol freeze | First attempt failed on missing values in case metadata (now written as `null`); second attempt succeeded. SHA-256 `2a1551271895…` | `runs/banking77_main_v1/protocol.json`, `runs/server_setup/freeze_verification.json` |
| Local test run (2026-10-08 to 2026-10-18 08:03 UTC) | 30 profiles x 4,067 cases = 122,010 first attempts: 91,255 valid correct, 19,672 valid incorrect, 409 schema violations, 10,614 JSON parse failures, 60 timeouts | `runs/test/banking77_main_v1/`, `runs/server_setup/final_evaluation.log` |
| Backup (2026-10-18) | Results, Python environment and CUDA backends in the repository; five trained encoder checkpoints in a private release | [RESTORE.md](RESTORE.md) |
| API runs (2026-10-26 to 2026-10-28) | Sol pilot, Terra low as reference, Terra high as exploratory extension | [API_RUNS.md](API_RUNS.md) |
| Synthetic banking OOS set | 98 human-approved requests no intent covers | [SYNTHETIC_OOS.md](SYNTHETIC_OOS.md) |

Corrections made during development, each with an archived record of the original attempt:

- **Qwen:** a raw output grammar put the JSON into the reasoning channel. Schema-aware
  final-answer enforcement fixed this without changing the prompt.
- **DeBERTa:** reentrant gradient checkpointing failed in the backward pass; the worker now
  uses non-reentrant checkpointing.
- **EXAONE:** the rendered prompt dropped the system message. Earlier results were
  invalidated and archived, and an equivalent template now matches the intended prompt
  bytes for all 60 validation requests. The notebook checks message delivery before
  inference.
- **GPT-OSS:** four HTTP 500s came from llama-server rejecting optional final-format
  metadata. A parser-only backend patch fixed it; prompts, deadlines and budgets did not
  change.

Llama 4 Scout and GPT-OSS-120B used CPU offload of expert weights to fit GPU memory.

## Original stages

The frozen notebook runs in stages through
`ma_env/bin/python -c "import frozen_source; frozen_source.load(stage='<stage>')"`. The
stage switch and the `RUN_GPT_6_1_SOL` flag (off for the whole local run) are excluded from
the frozen code hash.

1. **prepare:** downloads the official BANKING77 and CLINC150 releases and builds the
   8,002 / 2,001 / 3,080 split, a training-only label codebook, the five demonstrations
   and the annotation forms. No model calls.
2. **Annotation and configuration:** OOS judgments in `data/annotation/`, intent
   definitions reviewed, model artifacts and settings recorded in `config/local.json`.
3. **train:** seed-42 search over two learning rates and five epochs (macro-F1), then three
   seeds at the chosen setting and a validation-only rejection threshold per seed.
4. **pilot:** at most 20 validation cases per configuration with a technical review.
   Wrong or invalid answers are outcomes, never grounds for tuning.
5. **freeze:** verifies annotations, pilot checks, artifacts and assumptions, then archives
   protocol and notebook.
6. **evaluate:** all configurations sequentially, one request at a time, in a shared
   seed-42 case order. First attempts are never resubmitted.
7. **analyse:** rebuilds the exports from saved first attempts only.

## Chapter 4 outputs

`results/chapter4/` ([guide](../results/chapter4/chapter4_export_guide.md)) contains:

- **4.1** Accuracy, 77-class macro-F1, false rejection, per-class and confusion counts,
  2,000 paired bootstrap intervals, 29 planned McNemar tests with Holm adjustment.
- **4.2** JSON and schema validity, failure categories, enforced vs. prompt-only transitions.
- **4.3** OOS recall pooled and by banking / unrelated / uncertain, with exact intervals.
  Banking OOS (n = 24) is flagged as sparse.
- **4.4** Latency (median, p95), timeouts, resources, training effort, API tokens and costs.
- **4.5** Review samples of up to 100 errors per primary profile and 30 pairwise
  disagreements, next to population failure counts.

## Limits

The study compares complete configurations. It does not establish causal effects of model
size, precision or hosting, production capacity, institution-wide cost or legal
suitability. Device-wide telemetry can include other jobs on the server. OOS annotation
used visible model proposals and one human review, with no blind or independent second
annotation.
