# Sampled error and disagreement annotations

The Chapter 4 sheets contain **300 error rows and 60 disagreement rows** with
case-specific tags, rationales and explicit reviewer provenance. They come from an
**AI-assisted human review**: GPT-6.1 Sol with high reasoning in Codex was used as a
tool to draft the tags and rationales, and the thesis author then reviewed all 360
rows. There was one reviewer, the review was not blind, and no independent second
review or inter-rater agreement is recorded.

**Reviewer configuration:** The model and reasoning setting are author-reported. The
repository did not capture the Codex session's exact configuration. The author's review
is also author-reported and recorded in the `reviewer` section of `review_provenance.json`. No separate
Sol API evaluation was run for this review.

The review used the visible query, frozen intent definitions, fixed reference,
predicted label and saved outcome. It did not use or infer hidden reasoning.
No reference label, prediction, response, outcome, sample selection or numeric
benchmark score was changed. `api:zs_enforced` means Terra **low**, as in the
existing combined exports. The original samples contain Llama zero-shot enforced,
Terra-low zero-shot enforced and DeBERTa seed 42; they do not add high/GPT-OSS samples.

- `before_review/`: byte-identical CSV/LaTeX sheets and export metadata before
  annotation. Existing completed-run/setup checksum snapshots describe that
  earlier state; the current annotation changes are recorded separately here.
- `row_notes.tsv`: the recorded per-row qualitative observations and secondary
  codes, aligned to the unchanged archived row order.
- `annotations.jsonl`: keyed annotations with hashes of every row's non-review
  evidence fields. Primary error/reference-match tags follow the saved labels;
  the semantic notes can identify a competing plausible interpretation.
- `sample_tag_counts.csv`: tag counts within each sampled profile or pair.
  Tags overlap. Counts are not population error prevalence, and different models'
  error-conditioned samples are not comparable random samples of all requests.
- `review_provenance.json`: one file with four sections. `reviewer` says who reviewed
  and which AI tool was used, `codebook` gives the code meanings and limitations, `review`
  records when the AI draft was applied, the source and annotation hashes and that only the
  three reviewer fields changed, and `verification` holds the export checks.
- `artifact_checksums.json`: SHA-256 of every other file in this folder.

`reference_definition_tension` means a potential mismatch between the literal
query and the written reference definition. It is **not** a verified mislabel.
`underspecified_query` means context is missing, rather than a reference error.
The original benchmark scores remain authoritative for the quantitative analysis.
An independent second reviewer can still check the notes and record their own
identity. The replay script refuses to overwrite a different existing reviewer.

Reproduce the recorded annotations and synchronized LaTeX exports offline:

```bash
ma_env/bin/python scripts/complete_error_reviews.py
```

No API requests or model evaluations are launched. The standalone combined
exporter's review-preservation check now uses the current input review fields,
so legitimate annotations survive regeneration rather than being forced to
match the originally blank archive. Its inference and numerical analysis are
unchanged. The frozen empirical notebook is untouched.
