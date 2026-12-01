# Terra high preparation — execution held

Prepared on 2026-10-28 after the user's request for a reasoning-effort comparison.
**No high requests have been sent: zero pilot, zero final test, zero access probes.**
The user explicitly reserves launch until a subsequent direct “go”. The separate
execution hold is true and has no authorized stages or release instruction.

## Prepared evidence

- `manifest.json` / `manifest_hash.json`: separate high study, frozen parent and
  low-baseline provenance, model/effort, prompts/cases, prices, environment/client,
  source hash, amendment and analysis-plan hash.
- `ANALYSIS_PLAN.md`: prospective specification for this exploratory extension,
  chosen after viewing low/local test results. Three paired accuracy comparisons
  use a separate three-test Holm family; secondary outcomes and limits are recorded.
- `setup_verification.json`: all **12,261** prospective request variants checked
  against low (60 validation + 12,201 final). The sole request difference is
  `reasoning.effort: low -> high`. Also records hashes of protected prior artifacts.
- `archive/`: copies of the high runner, technical reviewer, full auditor,
  scheduling supervisor, preparation script, low-diagnosis script, amendment and
  standard prices. Original low scripts and all original experiments are unchanged.
- `prepared_artifact_checksums.json`: inventory of held preparation artifacts.
  It is not a pilot or completion certificate.

Focused verification passed **29 tests**, including the new high isolation,
authorization and mocked execution checks and the existing low runner/recovery
checks. No test sent live requests. The high runner's offline `check` passed.
The low diagnosis separately revalidated all 12,201 saved requests and scores.

The diagnosis, CSVs and source hashes are under
`results/chapter4/terra_low_diagnosis/`. Existing Chapter 4 exports are untouched;
future high-versus-low exports have a dedicated subfolder.

## Pending work after the direct go

Record the actual authorization and permitted stages, then launch and document
the high technical pilot, inspect its technical review, run the full evaluation
within the user's authorization, audit the saved evidence, export the planned
paired comparison, capture final checksums and save everything to GitHub.
Do not assume pilot/test success or fabricate completion artifacts in advance.

See `TERRA_HIGH_API.md` at the repository root for execution, audit and reporting
commands. Setup and checks do not release the hold. No background worker or
supervisor is started by preparation.
