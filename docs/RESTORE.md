# Restoring the server environment

The repository holds the complete local test run (122,010 responses from 30
configurations), all pilot and training evidence, the frozen protocol, annotations, raw
data and the Chapter 4 exports. A plain `git clone` is enough to read every result; nothing
below is needed for that. The repository is several GB because of the raw logs. It needs
no Git LFS.

## 1. What a local model run needs

Only new local model runs need a GPU server. The study ran on the HU Berlin GPU server
`spekulatius.hu-berlin.de` (AlmaLinux 9, Quadro RTX 8000, CUDA 11.8). Any comparable
machine works if it has:

- Linux with one NVIDIA GPU and its driver (`nvidia-smi`)
- the CUDA toolkit (`nvcc`), `cmake`, `git` and a C++ compiler (`g++`)
- Python 3.11 in a fresh virtual environment with the packages in
  [config/requirements.rerun.txt](../config/requirements.rerun.txt), installed with
  `pip install --no-deps -r config/requirements.rerun.txt`. That file is the frozen inventory
  [config/requirements.server.txt](../config/requirements.server.txt) without the Anaconda
  tools pip cannot install, and its header lists every change.
- disk space, which is the main constraint:

| Item | Size |
|---|---|
| The nine GGUF model files, downloaded on first use | about 210 GB in all, the largest about 65 GB |
| Trained encoder weights | 8.7 GB |
| Python environment | about 8 GB |
| This repository | about 5.5 GB |

Personal home folders are often too small (50 GB on spekulatius). Set `CODEMA_MODEL_CACHE` to a
folder on larger storage before the first run. A model file is only needed while that model
runs, so on tight storage the models can be run and removed one after another.

Check a machine without changing anything:

```bash
python3 scripts/build_llama_server.py --check
```

## 2. llama.cpp servers

The frozen run used llama.cpp at the pinned commit `7049ff0` in two builds: an unpatched
one for every local model except GPT-OSS, and one with the parser patch in
`config/backend_patches/` for GPT-OSS. The notebook builds both from source on first use,
with the original cmake settings, in `.runtime/llama.cpp/` and `.runtime/llama.cpp-diagnostics/`.
This takes a few minutes per build and was tested on spekulatius. To build them ahead of a run:

```bash
python3 scripts/build_llama_server.py
```

A rebuilt server has a different SHA-256 than the frozen one. Runs with it are therefore
saved as a reproduction under `runs/reproduction/<host>/`, and the build details are
recorded there. The packed Python environment and llama.cpp builds of the original run are
not part of this repository because they contain third-party binaries. Their inventories
and checksums remain in `snapshot/backends.json` and `snapshot/python-environment.json`,
and the archive itself is available from the author on request. With the archive parts in
`snapshot/`, `python3 scripts/restore_server_snapshot.py --restore backends python-environment`
unpacks them instead (this needs `zstd`).

## 3. Trained DeBERTa weights

The five original checkpoints (final seeds 13, 42, 2026 and the two learning-rate searches,
1,740,611,956 bytes each, about 8.7 GB in all) are kept outside Git as assets of the
[GitHub release](https://github.com/purplyde/Thesis_Information_Systems/releases/tag/codema-trained-encoder-snapshot-2026-10-18).
Names and SHA-256 values are in `snapshot/encoder_weights.json`.

The notebook fetches any missing file itself when a local run needs it
(`ensure_encoder_weights` in `chapter4.py`). To fetch them separately:

```bash
python3 scripts/restore_encoder_weights.py
python3 scripts/restore_encoder_weights.py --only seed_13 seed_42 seed_2026
python3 scripts/restore_encoder_weights.py --verify-only
```

The release is public, so no GitHub account or token is needed. The script
checks size and SHA-256 before saving, never overwrites differing weights and runs no
inference. A restore into an empty folder was tested
(`snapshot/encoder_weight_restore_verification.json`).

## Left out on purpose

- **Pretrained base models** (GGUF and Hugging Face blobs), listed in
  `snapshot/excluded_weights.json`. They can be downloaded again by their recorded
  revisions and checksums.
- **Credentials:** `.env`, user and cloud configuration, Git credentials.
- **Process state:** saved PID and status files and old logs are evidence, not something
  to restart.

The frozen protocol keeps the original absolute artifact paths. A run with missing weights
or new paths is a reproduction, not the original run; see the README's reproducibility
section.
