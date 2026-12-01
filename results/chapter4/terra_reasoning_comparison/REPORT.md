# Exploratory Terra high-minus-low comparison

See `../terra_high_diagnosis/REPORT.md` for the interpreted results and limits.

`primary_accuracy_comparisons.csv` implements the pre-high plan: three paired exact McNemar tests, Holm across three, with paired pointwise 95% bootstrap intervals (2,000 resamples, seed 42). The direction is high minus low. No original 29-comparison table was changed.

`quality_summary.csv`, `oos_rejection.csv`, `latency.csv`, `cost_and_tokens.csv` contain absolute metrics and secondary descriptive outcomes; `case_comparison.csv` preserves all 12,201 matched condition-case outcomes and `per_class_changes.csv` the 77 class results per condition. Known costs exclude pilots, retain missing bills as unknown, and include reasoning within output.

`analysis_manifest.json` records frozen-function provenance, source hashes and numerical output checksums. No API requests are made by this analysis. New qualitative interpretations require human review.
