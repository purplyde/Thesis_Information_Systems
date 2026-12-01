# Reproduce the held Terra-high setup

From the repository root, using the recorded Python environment:

```bash
ma_env/bin/python scripts/run_terra_high_api.py check
ma_env/bin/python -m unittest tests.test_terra_high_api_runner tests.test_terra_api_runner tests.test_terra_supervisor
```

These commands do not submit live model requests. A key is not needed for the
offline checks; `.env` is ignored and is never an experiment artifact.

`scripts/prepare_terra_high.py` verifies the immutable parent, compares every
prospective request with low, archives unchanged source and writes the held
preparation snapshot. It requires the hold still to be true and no prior high
submissions. It records the actual machine/environment; an existing manifest
cannot silently change machines or dependencies. Inspect the saved provenance
and use a separate documented extension rather than overwrite mismatched inputs.

`scripts/diagnose_terra_low.py` recomputes the descriptive low diagnosis offline.
It writes only `results/chapter4/terra_low_diagnosis/`, does not alter the saved
predictions or human-review files, and records fresh diagnostic timestamps. The
high setup retains the diagnosis hash as it stood at preparation.

Archived source files match their root counterparts as of preparation. The
original low runner/auditor/reviewer/supervisor, frozen notebook and parent
protocol remain intact. All preparation artifacts are tracked, including logs
and checksums; credentials and disposable `tmp/` work are excluded.

Live pilot/test and account probes remain prohibited until the user's subsequent
direct go is recorded. `TERRA_HIGH_API.md` and `ANALYSIS_PLAN.md` describe the
post-release sequence; no execution command bypasses the hold.
