# Matplotlib comparison tables

Generated from saved full-test exports by `analysis/model_comparison_tables.py`.
See [notebook usage](../../../analysis/README.md).

- `accuracy_by_condition.png` / `.pdf`: all model settings, three prompt
  conditions, separate DeBERTa seeds and pointwise accuracy intervals.
- `routing_<condition>.png` / `.pdf`: accuracy, F1 and rejection balance,
  including sparse banking OOS counts and exact intervals.
- `operations_<condition>.png` / `.pdf`: validity, supported-request response
  times and censored timeouts, with known Terra expenditure in a footnote.
- `terra_reasoning_effect.png` / `.pdf`: the separately planned paired
  high-minus-low comparison, latency and costs.
- `synthetic_banking_oos.png` / `.pdf`: correct rejections of the 98 synthetic banking
  out-of-scope requests per model and condition. The routing tables show the same
  counts in a column beside the test set's 24 banking OOS cases.
- `all_model_metrics.csv`: the 36-profile full-precision presentation data.
- `presentation_manifest.json`: source/output hashes, module hash and versions.

`<condition>` is `zs_enforced`, `five_enforced` or `zs_prompt_only`. No best
condition was selected for each model, and no encoder seeds were pooled.
Percentages use the denominators and limits printed on each table. Keep the
footnotes with the figures. No inference or frozen-notebook changes were made.
