# Readiness review before protocol freeze

All four user-authorized readiness steps completed. No protocol freeze or final evaluation was performed; commercial API execution remains disabled.

## Verified pilot/configuration compatibility

All 28 local pilot fingerprints match current runtime settings, prompt definitions, validation IDs, per-model backend binaries, output grammars and encoder threshold/training artifacts. All 30 executable local evaluation profiles have a compatible required pilot (the three encoder seeds use the prescribed seed-42 technical pilot). Saved generative requests retain every system instruction, definition and demonstration in the rendered input. Corrected EXAONE and GPT-OSS records replace their deficient review entries while original attempts remain archived. Annotation hashes match every trained seed threshold.

EXAONE correction: byte-equivalent native template without continue, system delivery verified, 40/40 enforced responses valid, previous timeout query completed in 3.7 seconds under the unchanged deadline. GPT-OSS correction: isolated native-parser patch accepts optional formatting metadata without adding constraints to prompt-only generation; native regression tests and corrected 60-request pilot passed. No incorrect prediction or prompt-only format failure was erased. No settings were tuned against test queries.

## Evaluation artifact storage

The notebook itself now acquires missing pinned files into the existing model paths with contiguous-prefix resume, bounded 64-MiB range requests, up to eight download workers, expected sizes and SHA256 verification. It evicts only configured owned weight/partial files whose model-directory metadata matches repository and immutable revision; unrelated files, encoder checkpoints, manifests and predictions are preserved. A runtime-level advisory lock prevents overlapping local model cache owners.

Scratch capacity usable after owned eviction is approximately 80.96 GB; largest model is Scout at 65.36 GB plus a 1-GiB free margin. Thus one complete model fits. No entire-roster caching is assumed. Current cached weights may be lost at logout/reboot; public pinned downloads and scratch capacity must remain available at execution. The protocol hashes verified persistent per-file artifact manifests instead of ephemeral GGUF cache files. Every load rechecks actual weight checksums; loading altered weights fails. Templates, parser patch, encoder checkpoints, server dependency inventory and resource documentation are part of the protocol inputs. Current backend binaries are pinned per model; corrected GPT-OSS uses its isolated executable.

## Shared resources and actual dependencies

The author permits either visible GPU; execution selects physical GPU0. Two Quadro RTX 8000 devices are visible with driver 610.57.04; their visible capacity is 46080 MiB each, and GPU0 had about 41 GiB free at the current probe. Another user's process occupies nearly all GPU1; no other-user process was changed. Forty logical CPUs are allowed by affinity, approximately 754 GiB host RAM is visible, and eight CPU threads are configured. These are observations and execution caps, not reserved CPU/RAM/VRAM quantities. There is no scheduler job or exclusive reservation. Original pilot hardware metadata remains unchanged for compatible fingerprints; explicit verified shared-access evidence is in server_resource_scope.json and the config's shared_resource_scope entry.

Existing ma_env Python 3.11.7, torch 2.7.1+cu118 and Transformers 4.57.6 completed full training and pilots. Native bf16 is unsupported on compute capability 7.5; fp32 encoder precision is retained. requirements.server.txt records actual installed versions without credential-bearing URLs. It is an inventory of the tested environment, including inherited packages, not a claim of clean dependency resolution. Original lock differences and inherited Conda pip-check failures remain documented; no shared environment was recreated or modified. The freeze verification continues to detect subsequent dependency changes.

## Scenario review

All six original scenarios and numerical assumptions are unchanged: local/external processing permission crossed with 1, 2.5 and 5-second deadlines; minimum in-scope accuracy 0.90, banking OOS recall 0.80, maximum false rejection 0.05, maximum technical failure 0.01, interval bounds, minimum banking n=50, monthly volume 100000 and assumed OOS mix 0.10. These are illustrative study assumptions, not institutional requirements or measured production workloads. Runtime timeout 120 seconds exceeds every scenario deadline. No threshold was relaxed to improve eligibility.

The retained banking OOS test denominator is 24. It remains sparse, below the scenario minimum; banking rejection eligibility remains unassessed even if other observed criteria pass. Pooled or unrelated OOS recall cannot replace this evidence.

## Verification and next action

All 27 Python tests pass, including partial-download resume, wrong-range rejection, unrelated-file preservation, cache locking and full-message delivery. The readiness audit hashes persistent inputs and checks successful pilot compatibility without creating a frozen protocol. The updated notebook prepare stage is also verified separately in the existing kernel. Evidence: runs/server_setup/readiness_audit.json and logs. Ready for an explicitly authorized local protocol freeze; commercial reference remains unresolved and disabled. Do not start E1/E2 test inference until after authorized freeze.
