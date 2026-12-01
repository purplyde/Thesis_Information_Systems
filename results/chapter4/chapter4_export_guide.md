# Combined local and Terra Chapter 4 exports

**`api:*` means GPT-6.1 Terra with low reasoning, not Sol.** See `profile_model_mapping.csv` for every configuration.

This export combines the unchanged frozen local run with the separately documented Terra extension. All 134,211 first attempts are represented. The original local-only exports and checksums are in `results/archive/chapter4_local_only_banking77_main_v1/`.

# Chapter 4 export guide

Parent study `banking77_main_v1` was frozen 2026-10-08T13:56:32.318632+00:00. 33 of 33 intended profiles complete. In-scope n=3080; confirmed OOS n=987; banking OOS n=24. Banking evidence is sparse (<50); model-assisted annotation with one human review and no blind consistency check.

## 4.1 Intent Classification Accuracy
Use 4_1_in_scope_quality, per-class confusion tables, primary_contrasts and encoder_seed_summary. Primary success is valid and correct over all cases, including failures. Intervals are pointwise; no seed pooling.

## 4.2 API-Readiness and Schema Adherence
Use 4_2_validity, failure_categories and enforcement_transitions. Structural gains and lost correct routes are distinct. Encoder serialization is part of its evaluated pipeline.

## 4.3 Banking-Related and Unrelated OOS Rejection
Use annotation_counts, 4_3_oos_rejection and paired_oos_differences. Report denominators and exact intervals; excluded/ambiguous cases have no inferred score. Do not call this covariate-shift robustness.

## 4.4 Response Time, Resource Use and API Expenditure
Use latency, loading/training/inference resources and API ledgers. Censored timeouts are not completed responses; device telemetry includes shared workloads. Unknown billing remains unknown. Volume estimates are conditional API expenditure, not bank total cost or throughput.

## 4.5 Deep Error Analysis
Sampled sheets contain case-specific tags and rationales drafted with GPT-6.1 Sol in Codex and reviewed by the author, with reviewer provenance; there is no independent second review. Use failure_populations for counts. Qualitative tags are not population prevalence. Do not tune tested configurations from these errors.

## Interpretation for Chapter 5
Use scenario_selection. Processing eligibility precedes quality; unresolved institutional conditions remain unassessed. No benchmark result establishes legal compliance, production availability, transaction safety or a causal model-size/precision effect.

## Combined-analysis provenance and interpretation
All original analysis functions are reused from the frozen notebook. A temporary symlink view locates the completed source journals; only unused heavyweight request/payload fields are omitted in memory. No inference, training, annotation edits, threshold changes or case exclusions occur. Original local point estimates and intervals reproduce the archived exports.

All 29 planned primary comparisons are now available with Terra in the amended commercial slot. Holm adjustment is recomputed across all 29 available tests, rather than the 10 available in the local-only export; adjusted p-values can therefore change without any local prediction changing. Sol has no final benchmark predictions and is never included as an evaluated quality profile.

The cost ledger includes 12,201 Terra test attempts, 60 Terra pilot attempts and 60 retired Sol pilot attempts. Retired Sol pilot costs use separate `retired_sol:*` profile identifiers and model labels, so the two models are never pooled. The overall known saved-usage expenditure includes both pilots; four Terra test costs remain unknown. Empty API volume estimates mean complete mixed-scope costs are unavailable, not zero expenditure. CSV files preserve numeric precision; LaTeX rounds display values.

API provider resources are unobserved. Resource rows from completed resume segments do not reconstruct all API wall-clock time or stopped segments; use launch/recovery logs for those gaps. Local telemetry retains its original shared-device scope. API timing was measured on the Mac after the local run.

Terra-low and the original sampled error/disagreement sheets now have review entries drafted with GPT-6.1 Sol in Codex and reviewed by the author. See error_review_provenance/ for the rubric, unchanged pre-review copies and review provenance. No independent second review or inter-rater agreement is claimed. Banking OOS remains sparse at 24 cases; institutional criteria remain unassessed.

Reproduce offline: `ma_env/bin/python scripts/export_chapter4_with_terra.py`. See `analysis_manifest.json` and `export_verification.json` for sources, code hashes and checks.
