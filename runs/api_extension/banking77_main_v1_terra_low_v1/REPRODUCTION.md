# Reproduce and inspect the Terra low pilot

Start with `PILOT_REPORT.md`. All 60 validation requests and raw responses are in
`pilot/banking77_main_v1_terra_low_v1/`, with one directory per condition.
`pilot_execution.log` records the run. `technical_review_evidence.json` records
all checks, outcomes, latency and request-level usage/costs; `technical_review.json`
contains the completed technical review. `pilot_review.log` preserves review output.

The exact selected model, reasoning effort, prices, cases, prompt version, client
and complete Python package versions are in `manifest.json`, verified by
`manifest_hash.json`. Original study inputs remain in the repository and are
referenced by their original checksums. Original code, predictions and Sol pilot
were preserved; see `completion_verification.json`.

`archive/` contains the exact Terra runner, offline review script, frozen notebook,
price configuration, amendment, blank credential example and environment record.
`archive/requirements.api.txt` pins the dependency closure needed by the API runner
on the pilot platform. `api_environment.json` records the complete original package
inventory. A lightweight fresh environment can inspect/run a new extension, but
resuming this exact extension requires its unchanged recorded environment/client.

From the repository root, inspect readiness without inference:

    ma_env/bin/python scripts/run_terra_api.py check

Reproduce the technical review offline, without more API requests:

    ma_env/bin/python scripts/review_terra_pilot.py

That review updates the current review timestamp and report. The checksums in
`pilot_artifact_checksums.json` describe the pilot completion snapshot; regenerating
reports or later execution-state changes can alter those files. Raw pilot journals,
archived sources and the original manifest should remain unchanged.

`tests.log` records all 59 passing tests, including offline-review reproduction,
tampered-request rejection, missing-record rejection, prompt parity, no retries,
original-input verification and the final-evaluation hold.

The existing Git ignore exceptions include these artifacts. They are staged with
the project API sources/configs/docs. Staging is local: commit and push before
expecting the files in another clone. The private `.env` credential file is ignored
and is never part of this archive. Set your own API key privately when needed.

This pilot does not authorize final evaluation. `execution_hold.json` remains true,
there are no final test submission journals, and no automatic run is scheduled.

## Completed full evaluation

The full run is now complete; statements about holds above describe the pilot
completion snapshot. Current completion evidence is `EVALUATION_REPORT.md`,
`evaluation_completion.json`, `evaluation_independent_checks.json`, and the full
`test/` journals. `evaluation_supervisor_status.json` reports completion.

Reproduce the full offline audit with:

    ma_env/bin/python scripts/audit_terra_evaluation.py

Its archived source is `archive/audit_terra_evaluation.py`; scientific dependencies
are recorded in `archive/requirements.analysis.txt` and the complete environment
in the manifest/audit report. The audit sends no API requests. It checks saved
inputs without claiming that its host must be the original execution machine.

The original pilot checksum inventory remains a historical snapshot. The final
`evaluation_artifact_checksums.json` inventories the completion snapshot, excluding
itself. Regenerating reports or audits updates their timestamps and requires a new
completion inventory; immutable raw journals, original manifests and archived
execution code should retain their checksums. Unknown costs for four HTTP errors
remain null and are not replaced with zero.
