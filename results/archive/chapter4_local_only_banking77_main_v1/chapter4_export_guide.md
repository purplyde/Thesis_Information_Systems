# Chapter 4 export guide

Study `banking77_main_v1`, frozen 2026-10-08T13:56:32.318632+00:00. 30 of 33 intended profiles complete. In-scope n=3080; confirmed OOS n=987; banking OOS n=24. Banking evidence is sparse (<50); model-assisted annotation with one human review and no blind consistency check.

## 4.1 Intent Classification Accuracy
Use 4_1_in_scope_quality, per-class confusion tables, primary_contrasts and encoder_seed_summary. Primary success is valid and correct over all cases, including failures. Intervals are pointwise; no seed pooling.

## 4.2 API-Readiness and Schema Adherence
Use 4_2_validity, failure_categories and enforcement_transitions. Structural gains and lost correct routes are distinct. Encoder serialization is part of its evaluated pipeline.

## 4.3 Banking-Related and Unrelated OOS Rejection
Use annotation_counts, 4_3_oos_rejection and paired_oos_differences. Report denominators and exact intervals; excluded/ambiguous cases have no inferred score. Do not call this covariate-shift robustness.

## 4.4 Response Time, Resource Use and API Expenditure
Use latency, loading/training/inference resources and API ledgers. Censored timeouts are not completed responses; device telemetry includes shared workloads. Unknown billing remains unknown. Volume estimates are conditional API expenditure, not bank total cost or throughput.

## 4.5 Deep Error Analysis
Complete sampled review sheets; use failure_populations for counts. Qualitative tags are not population prevalence. Do not tune tested configurations from these errors.

## Interpretation for Chapter 5
Use scenario_selection. Processing eligibility precedes quality; unresolved institutional conditions remain unassessed. No benchmark result establishes legal compliance, production availability, transaction safety or a causal model-size/precision effect.
