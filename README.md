# Evaluating Small vs. Large Language Models for API-Ready Intent Classification in Highly Regulated Banking Environments

**Type:** Master's Thesis

**Author:** Havin Akdag

**1st Examiner:** Prof. Dr. Stefan Lessmann

**2nd Examiner:** Prof. Dr. Jan Mendling

![Supported-intent accuracy across all 36 configurations](results/chapter4/model_comparison_tables/accuracy_by_condition.png)

## Table of Content

- [Summary](#summary)
- [Working with the repo](#working-with-the-repo)
    - [Dependencies](#dependencies)
    - [Setup](#setup)
- [Reproducing results](#reproducing-results)
    - [Training code](#training-code)
    - [Evaluation code](#evaluation-code)
    - [Pretrained models](#pretrained-models)
- [Results](#results)
- [Project structure](#project-structure)
- [License](#license)

## Summary

When a bank sends a customer’s request to the wrong service, someone has to redirect it and the customer waits longer for help. Some requests are difficult to route because they use familiar banking terms to ask about services the routing system does not cover. A system may classify most supported requests correctly but still send customers to a service that cannot help them.

This thesis aims to help banks assess whether a routing system can correctly assign supported requests, recognize unsupported ones and return its decision on time in a format the next system can read. It uses Task-Technology Fit to turn these requirements into evaluation criteria. The same tests are applied to locally hosted generative models, a commercial language model and a fine-tuned encoder so that a bank can compare their performance under the same conditions.

No configuration met all the criteria for automatic routing. Even without a time limit, none of the generative configurations met the accuracy requirement for supported requests. The encoder correctly routed 91.1% of supported requests on average and had the shortest median response time. However, no adjustment to its decision threshold could meet both rejection criteria in this evaluation. Before automating routing, a bank should test how often a system turns away requests it could handle and how often it assigns unsupported requests to a service that cannot help.

**Keywords**: intent classification, large language models, small language models,
banking, out-of-scope detection, Task-Technology Fit, structured output, BANKING77

**Full text**: the thesis PDF is in this repository's [Releases tab](https://github.com/purplyde/Thesis_Information_Systems/releases).

## Working with the repo

### Dependencies

- **Python 3.11.** [requirements.txt](requirements.txt) pins every package with platform
  markers (macOS and Linux). [requirements.in](requirements.in) lists the direct
  dependencies.
- **Local model runs** additionally need Linux with one NVIDIA GPU, the CUDA toolkit,
  `cmake`, `git`, a C++ compiler, the packages in
  [config/requirements.rerun.txt](config/requirements.rerun.txt) and about 230 GB of disk
  space, mostly for the model files. The study ran on the
  HU Berlin GPU server `spekulatius.hu-berlin.de` (Quadro RTX 8000, CUDA 11.8). On first
  use the notebook builds the two llama.cpp servers it needs from the pinned source, which
  takes a few minutes. `python3 scripts/build_llama_server.py --check` tells whether a
  machine is ready ([restore guide](docs/RESTORE.md)).
- **Terra runs** need an OpenAI API key.

Reading the saved results needs none of the GPU or API parts.

### Setup

1. Clone this repository. It takes about 5.5 GB on disk because it contains every saved model response.
```bash
git clone https://github.com/purplyde/Thesis_Information_Systems.git
cd Thesis_Information_Systems
```

2. Create a virtual environment and activate it:
```bash
python3.11 -m venv ma_env
source ma_env/bin/activate
```

3. Install the requirements and register the Jupyter kernel:
```bash
pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name ma_env --display-name 'Python (ma_env)'
```

4. Only for paid Terra runs: copy `.env.example` to `.env` and set `OPENAI_API_KEY`.

## Reproducing results

Open [empirical_chapter4.ipynb](empirical_chapter4.ipynb) from the repository root and press
**Run All**. It calls four steps in [chapter4.py](chapter4.py):

| Step | What it covers |
|---|---|
| `study.main_evaluation()` | 9 local models x 3 prompt conditions, 3 encoder seeds and Terra (low reasoning) on 4,067 frozen test queries |
| `study.terra_high()` | Exploratory extension: Terra with high reasoning on the same queries |
| `study.synthetic_oos()` | 98 human-approved synthetic banking requests that no intent covers ([details](docs/SYNTHETIC_OOS.md)) |
| `study.results()` | Comparison tables and figures |

Every step checks for saved results first and only runs what is missing. All results are in
the repository, so a fresh clone shows them without running any model. **Run All** therefore
does not repeat the study. A complete new run requires moving the saved run records under
`runs/` aside first. Paid API calls are off unless `ALLOW_PAID_API_CALLS = True` is set in
the notebook. The full local evaluation took about 10 days on one GPU.

The frozen study code is in [chapter4_frozen.py](chapter4_frozen.py), moved verbatim from
the original notebook. [frozen_source.py](frozen_source.py) checks it against the code
fingerprint in the frozen protocol (`runs/banking77_main_v1/protocol.json`) before every run
and refuses edited code. On the original server setup new runs go to the original folders.
On any other setup they are saved as a labelled reproduction under
`runs/reproduction/<host>/`, with model, data, prompt and code fingerprints still checked and
every difference recorded.

### Training code

The encoder training is `train_encoders()` in [chapter4_frozen.py](chapter4_frozen.py),
the `train` stage of the original workflow ([stages](docs/HISTORY.md#original-stages)). It
searched two learning rates over five epochs on seed 42 (validation macro-F1), then trained
seeds 13, 42 and 2026 at the chosen setting (learning rate 2e-5, four epochs) and set a
validation-only rejection threshold per seed. Logs, selection and thresholds are in
`runs/training/` and `models/encoder/`. The trained weights are part of the frozen protocol,
so the notebook downloads them instead of retraining. The generative models are not trained.

### Evaluation code

`study.main_evaluation()`, `study.terra_high()` and `study.synthetic_oos()` run the frozen
evaluation (one first attempt per query, no retries) and `study.results()` shows the
exports. Every saved run can be re-checked offline without any model, for example
`scripts/audit_terra_evaluation.py` or `scripts/export_chapter4_with_terra.py`. See
[docs/API_RUNS.md](docs/API_RUNS.md) and the [scripts](#scripts) below.

### Pretrained models

- **Trained DeBERTa encoders:** the notebook downloads the five original checkpoints (three
  final seeds, two learning-rate searches, 1.7 GB each) from this repository's
  [GitHub release](https://github.com/purplyde/Thesis_Information_Systems/releases/tag/codema-trained-encoder-snapshot-2026-10-18)
  and checks each against the SHA-256 values in `snapshot/encoder_weights.json`
  (`ensure_encoder_weights` in [chapter4.py](chapter4.py)). This happens only when a local
  model run is needed. No GitHub account or token is required
  ([restore guide](docs/RESTORE.md#3-trained-deberta-weights)).
- **Local generative models:** public GGUF files from Hugging Face, pinned by revision and
  SHA-256 in the frozen protocol and downloaded on demand.

## Results

Five-example prompt with enforced JSON and the three encoder seeds. Accuracy, macro-F1 and false rejection refer to the 3,080 supported test
queries. OOS recall refers to 987 unsupported CLINC150 queries, of which 24 concern banking.
Synthetic counts rejections of the 98 unsupported synthetic banking requests.

| Model | Accuracy % | Macro-F1 % | False rejection % | OOS recall % | Banking OOS | Synthetic | Median s |
|---|---|---|---|---|---|---|---|
| Llama 3.2 3B | 63.96 | 60.56 | 0.00 | 47.11 | 0/24 | 2/98 | 0.38 |
| Ministral 3 8B | 78.12 | 77.72 | 0.55 | 98.18 | 19/24 | 61/98 | 0.85 |
| Phi-4 | 72.95 | 73.00 | 3.02 | 99.70 | 23/24 | 94/98 | 1.34 |
| Magistral Small | 79.97 | 80.02 | 0.94 | 99.39 | 22/24 | 77/98 | 2.19 |
| Qwen3.8 27B | 75.36 | 80.00 | 2.47 | 97.87 | 22/24 | 88/98 | 5.76 |
| Muse Glimmer 30B | 81.98 | 82.08 | 1.95 | 99.70 | 23/24 | 95/98 | 2.82 |
| EXAONE 4.0 32B | 75.32 | 76.17 | 4.38 | 99.59 | 23/24 | 93/98 | 4.27 |
| Llama 4 Scout 17B-16E | 77.27 | 78.50 | 4.61 | 98.99 | 21/24 | 91/98 | 28.79 |
| GPT-OSS 120B (medium) | 86.56 | 86.37 | 1.07 | 97.97 | 21/24 | 88/98 | 17.40 |
| GPT-6.1 Terra (low) | 82.31 | 84.99 | 8.05 | 99.80 | 23/24 | 98/98 | 1.23 |
| GPT-6.1 Terra (high)\* | 82.14 | 84.75 | 7.99 | 99.80 | 23/24 | 98/98 | 1.45 |
| DeBERTa-v3-large, seed 13 | 90.52 | 92.60 | 4.77 | 90.68 | 18/24 | 69/98 | 0.03 |
| DeBERTa-v3-large, seed 42 | 91.43 | 93.40 | 4.45 | 94.02 | 19/24 | 72/98 | 0.03 |
| DeBERTa-v3-large, seed 2026 | 91.36 | 93.57 | 4.90 | 93.62 | 21/24 | 79/98 | 0.03 |

\* Exploratory extension chosen after seeing the low results.

All tables with confidence intervals, the other two prompt conditions, paired tests,
latency and costs are in [results/chapter4/](results/chapter4/chapter4_export_guide.md) and
as figures in [results/chapter4/model_comparison_tables/](results/chapter4/model_comparison_tables/README.md).
`study.results()` and `scripts/export_chapter4_with_terra.py` reproduce them from the saved
responses.

## Project structure

| Path | Content |
|---|---|
| `empirical_chapter4.ipynb` | The notebook to run |
| `chapter4.py` | The four notebook steps |
| `chapter4_frozen.py`, `frozen_source.py` | Frozen study code and its fingerprint check |
| `data/` | BANKING77 and CLINC150 sources, splits, annotations, synthetic query set |
| `config/` | Model configuration, intent definitions, out-of-scope codebook, API prices |
| `runs/` | Frozen protocol, raw requests and responses, training, pilots, logs |
| `results/chapter4/` | Chapter 4 tables, figures and error reviews ([guide](results/chapter4/chapter4_export_guide.md)) |
| `models/encoder/` | Encoder configurations, tokenizers, thresholds (weights are downloaded) |
| `analysis/` | Comparison tables shown by `study.results()` |
| `scripts/` | Runners, audits and restore tools for individual parts |
| `tests/` | Offline tests: `ma_env/bin/python -m unittest discover -s tests` |
| `snapshot/` | Encoder weight list, plus inventories and checksums of the original server environment |
| `tools/` | The annotation and review web apps used for the human labels |
| `docs/` | Further documentation (below) |

### Scripts

The notebook needs none of these directly. They are the individual steps behind it and the
evidence trail of how each part was run. The saved run records name them by path, so they
stay in one folder.

| Purpose | Scripts |
|---|---|
| Main local evaluation | `run_frozen_evaluation.py`, `run_formal_pilot.py`, `report_formal_pilot.py`, `audit_readiness.py` |
| Model checks before the freeze | `model_smoke.py`, `model_report.py`, `encoder_smoke.py` |
| Terra, low reasoning | `run_terra_api.py`, `review_terra_pilot.py`, `supervise_terra_evaluation.py`, `audit_terra_evaluation.py`, `diagnose_terra_low.py` |
| Terra, high reasoning | `run_terra_high_api.py`, `prepare_terra_high.py`, `review_terra_high_pilot.py`, `supervise_terra_high_evaluation.py`, `watch_terra_high_progress.py`, `finalize_terra_high.py`, `audit_terra_high_evaluation.py`, `diagnose_terra_high.py` |
| Synthetic out-of-scope set | `run_synthetic_oos.py` |
| Exports and reviews | `export_chapter4_with_terra.py`, `export_terra_reasoning_comparison.py`, `complete_error_reviews.py`, `import_claude_review.py` |
| Environment and weights | `build_llama_server.py`, `create_server_snapshot.py`, `restore_server_snapshot.py`, `backup_encoder_weights.py`, `restore_encoder_weights.py` |
| GPT-6.1 Sol (pilot only) | `run_sol_api.py` |
| Audits without Git history | `record_post_archive_edits.py` |

Every offline check, audit, diagnosis and export can be re-run at any time and reproduces the
saved results. Only timestamps and script fingerprints in the rewritten records change. Files
that changed after a run was archived (for example the reworked notebook) are accepted only if
Git shows they were unchanged when the run was archived, and the audit lists them. This
repository has a fresh Git history, so `runs/post_archive_edits.json` takes the place of that
check. It was written from the full history by `record_post_archive_edits.py` and lists each
such file with its hash at the run and after the edit. An audit accepts only those files with
exactly those hashes. Three kinds
of step are tied to a place: the model runs need the GPU server or an API key,
`audit_readiness.py` re-checks pilot fingerprints that contain the original server paths and
llama-server build, and `prepare_terra_high.py` without `--verify` only works before execution.

### Documentation

- [docs/API_RUNS.md](docs/API_RUNS.md): the Terra low and high runs and the Sol pilot
- [docs/SYNTHETIC_OOS.md](docs/SYNTHETIC_OOS.md): the synthetic banking out-of-scope set
- [docs/HISTORY.md](docs/HISTORY.md): how the study was built and run, step by step, with evidence
- [docs/RESTORE.md](docs/RESTORE.md): restoring the server environment and trained weights

## License

The code in this repository is released under the [MIT License](LICENSE). This covers the
Python modules, scripts, tests, tools and notebook written for the thesis.

Third-party material keeps its own license:

- **BANKING77** ([Casanueva et al., 2020](https://github.com/PolyAI-LDN/task-specific-datasets)):
  CC BY 4.0. Copies and splits are in `data/`.
- **CLINC150** ([Larson et al., 2019](https://github.com/clinc/oos-eval)): CC BY 3.0. The
  out-of-scope queries are in `data/`.
- **DeBERTa-v3-large** ([Microsoft](https://huggingface.co/microsoft/deberta-v3-large)): MIT.
  The trained encoder weights in the release are fine-tuned from it.
- **llama.cpp** ([ggml-org](https://github.com/ggml-org/llama.cpp)): MIT. It is built from
  source on first use and not redistributed here.
- **Local generative models**: downloaded from Hugging Face under each model's own license
  and not redistributed here.
