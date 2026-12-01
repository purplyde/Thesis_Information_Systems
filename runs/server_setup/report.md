# Server setup verification

Existing local configuration changes were backed up under runs/server_setup before fetching. HEAD and origin were both e58717f; no incoming commits or merge were needed. No credentials were written to tracked files. A credential embedded in the existing Git remote was exposed by remote inspection; rotate it.

## Preparation and annotations

The actual notebook prepare stage executed in the existing ma_env Jupyter kernel, including after the cache correction. All 1100 reviewed proposals accepted; retained OOS validation 100, test 987. Test domain counts: banking 24, unrelated 955, uncertain 8; 13 test candidates excluded by reviewed scope. No blind consistency/adjudication requirement. Banking evidence remains sparse. No test queries were used for model inference or tuning.

## Environment and resources

Python 3.11.7, torch 2.7.1+cu118, CUDA 11.8 build, transformers 4.57.6; CUDA available. Both visible GPUs are Quadro RTX 8000, capability 7.5, driver 610.57.04. Native bf16 unsupported on this architecture; encoder fp32 retained. GPU0 had 3815/46080 MiB occupied; GPU1 44535/46080 MiB. Proposed device changed from CUDA1 to CUDA0, but remains unscheduled pending authorization. Forty CPUs are allowed by affinity and 809625649152 bytes RAM are visible; no scheduler job/grant or CPU/RAM entitlement was discovered. Allocation remains unverified and allocated quantities remain null. No other user's process was altered.

Existing ma_env was inspected, not recreated. Notebook preparation and Trainer imports pass. There are 131 platform-applicable dependency-lock differences, so the full study lock is not claimed installed. pip check fails on three inherited Conda issues: missing requests-mock and fuzzytm, and clyent version mismatch. Raw package differences and environment probe are archived; no shared Anaconda package changed.

## Backend and artifacts

Existing CUDA llama-server runs and enumerates both devices. Exact clean source commit: 7049ff0cbeb1f5ead231de4522af6b75d8d773c0; no rebuild needed. All eight previous artifact revisions, files, sizes and SHA256 values verified against immutable public repository metadata. Their prior smoke tests remain development evidence, not formal-pilot checks. Evicted weights are not described as currently present.

Resolved Llama artifact: bartowski/Llama-3.2-3B-Instruct-GGUF at 5ab33fa94d1d04e903623ae72c95d1696f09f9e8, Llama-3.2-3B-Instruct-Q4_K_M.gguf, local SHA256 6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff, matching repository metadata. Encoder remains pinned to 64a8c8eab3e352a784c658aef62be1662607476f. Cached GPT-OSS was rehashed: SHA256 582bd40f6886200101f4c4ed9f25f3fe80cc14c86e9e2b37746cd8904a0c622d matches the pinned artifact. Embedded GGUF metadata for cached Llama and GPT-OSS archived separately. Observed upstream revisions are not independently verified conversion lineage.

Notebook technical correction: configured existing cache paths are reused only after their expected SHA256 matches; downloads are also checked before loading. This avoids duplicate cache storage for Llama and GPT-OSS. Targeted valid-cache and corrupted-checksum fixture checks pass; all 21 repository tests pass. The fixture tests exercise isolated scheduling/protocol code, not actual study freeze/evaluation.

## Training and pilot

No full encoder training launched: permission/entitlement for GPU0 and CPU/RAM limits remains unanswered. No allocation is inferred solely from visible free memory. Formal pilot stage was attempted and stopped at its prerequisite assertion because definitions_reviewed remains false. Annotation is complete; the missing part of that combined assertion is definition review. No model requests were sent and no pilot technical checks were marked passed. No new trained classifier, thresholds or validation accuracy are claimed.

Remaining decisions: direct shared GPU0 permission or scheduler grant and CPU/RAM limits; training-only review of all 77 intent definitions with a review note; dependency compatibility for full training; bounded storage for evicted model weights. The full encoder search, three fits, thresholds and formal model pilots remain to be performed after prerequisites are resolved.

RUN_GPT_6_1_SOL remains False. No commercial API calls, actual protocol freeze or final evaluation performed. Paper roster, study design, semantic prompts, seeds, LR search and sparse-banking limitation preserved.

**Not ready for protocol freeze.**


## Follow-up: shared GPU use authorized

The user authorizes use of either GPU. GPU1 process 618194 is owned by [redacted] and GPU0 process 174983 by [redacted]; they are not our cached model servers and were left running. Physical GPU0 selected for the experiment with CUDA_VISIBLE_DEVICES=0, OMP/MKL threads=8 and existing HF cache. No exclusive allocation invented.

The prescribed train stage has launched in the existing ma_env and completed actual optimizer steps for seed-42 learning-rate search 1e-5 (2505 steps over five epochs). It is running, not completed; validation selection, second search, three final fits and thresholds remain pending. Progress logs: runs/server_setup/train.log and runs/training/search_1e-05.log. Tool session ID 66454.

Codex reviewed all 77 existing intent definitions against the 385 remaining-training codebook examples, with no validation/test inputs. No wording changes proposed; neighboring-label ambiguities recorded in definition_review.md. Author approval requested; definitions_reviewed remains false pending that response. Inherited Conda pip-check failures have not prevented the initial training steps, but complete environment compatibility is not asserted.

**Note (added 2026-11-28):** The usernames of two other server users were replaced with [redacted]. Nothing else in this report was changed.
