# Matplotlib model-comparison tables

Use the completed local, Terra-low and Terra-high exports without executing or
editing the frozen notebook. No API calls, inference, new tests of significance,
seed pooling or selection of a best condition take place in this module.

The main notebook shows these tables in `study.results()`. To use them on their own,
call:

```python
from analysis.model_comparison_tables import ModelComparisonTables

tables = ModelComparisonTables()
tables.show_all(condition="zs_enforced")
```

Choose `"zs_enforced"`, `"five_enforced"` or `"zs_prompt_only"`. This changes
the routing and operational comparisons; the accuracy overview always includes
all three prompt conditions and all encoder seeds. Encoder rows represent the
same supervised runs in each comparison, not new runs under each prompt.

Call individual methods to display one table or work with its Figure:

```python
tables.accuracy_table()
tables.routing_table(condition="five_enforced")
tables.operations_table(condition="five_enforced")
tables.terra_reasoning_table()
```

The four table types answer different questions:

| Method | Contents | Purpose |
| --- | --- | --- |
| `accuracy_table()` | All conditions, accuracy and pointwise 95% bootstrap intervals; separate encoder-seed column | Compare accuracy without choosing each model's best prompt on the test set |
| `routing_table(condition)` | Accuracy, macro-F1, false rejection, pooled OOS rejection and banking OOS counts/exact intervals | Make the rejection tradeoff and sparse banking evidence visible |
| `operations_table(condition)` | Valid outputs, in-scope median/p95 latency and censored timeouts; known Terra expenditure in a footnote | Compare measured pipeline operation while retaining missing-cost information |
| `synthetic_oos_table()` | Correct rejections of the 98 synthetic banking out-of-scope requests, all conditions and encoder seeds, exact 95% intervals and invalid counts | Show the separate synthetic set without pooling it with the test set's 24 banking OOS cases |
| `terra_reasoning_table()` | Paired high-minus-low effects, intervals, corrected/lost answers, Holm p-values, latency and known costs | Show the separately planned exploratory reasoning comparison |

Purple rows are the two API reasoning settings; green rows are the three encoder
seeds. All **36 full-test profiles** are included: nine local generative models
and two Terra settings under three conditions, plus three supervised seeds.
Sol has a technical pilot only and therefore no comparable full-test row.

`tables.data` returns a copy of the normalized full-precision results, including
source model names, conditions, denominator counts and unknown API-usage counts.
Pass `results_dir=...` to the constructor if the exports live elsewhere. The
default path is resolved from the module, independently of notebook cwd.

Save figures for sharing or the thesis:

```python
paths = tables.save_all()  # all conditions: 8 tables, each as PNG and vector PDF
paths = tables.save_all("my_tables", condition="five_enforced")  # 4 tables
```

For custom Figure work, `tables.plot_all(condition="zs_enforced")` returns a
dictionary of four figures. Each figure's `comparison_table` attribute exposes
the Matplotlib Table. `show_all` displays them with `plt.show()` and returns None.
The module does not force a backend or change global plotting styles.

From Terminal:

```bash
MPLBACKEND=Agg ./ma_env/bin/python analysis/model_comparison_tables.py
```

The default destination is `results/chapter4/model_comparison_tables/`. PNG/PDF
files, `all_model_metrics.csv` and `presentation_manifest.json` identify the
presentation outputs, data sources, module hash and library versions. Source
CSV estimates, original notebooks, raw runs and existing exports stay unchanged.

The main observed result is consistent across conditions: DeBERTa leads supported
accuracy (90.52–91.43% across seeds), and GPT-OSS leads the generative models
(86.23–86.69%). Terra low is 78.93–82.31%, high 79.03–82.14%; the paired high-low
accuracy comparisons show no distinguishable gain after the planned Holm
adjustment. These are results for the measured pipelines, not a causal comparison
of model size, quantization or computational budgets.

Keep the footnotes when reusing the figures. Accuracy intervals are pointwise;
banking OOS has only 24 cases; API high was chosen after low outcomes were known.
Local models ran on the university server, not on this Mac. Host, load and date
differ across latency measurements. API costs are test-only known usage before
tax; incomplete bills stay unknown and local operating/training costs are not zero.
