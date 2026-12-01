"""Offline paired Terra high-minus-low analysis under the pre-high analysis plan."""
import ast
import importlib.metadata
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest

try:
    from scripts import run_terra_api as low
    from scripts import run_terra_high_api as high
except ModuleNotFoundError:
    import run_terra_api as low
    import run_terra_high_api as high

ROOT = high.ROOT
BASELINE = ROOT / 'runs/api_extension/banking77_main_v1_terra_low_v1'
HIGH = ROOT / 'runs/api_extension/banking77_main_v1_terra_high_v1'
OUT = ROOT / 'results/chapter4/terra_reasoning_comparison'
DIAGNOSIS = ROOT / 'results/chapter4/terra_high_diagnosis'


def classify(row):
    if row['success']:
        return 'correct'
    if row['scope'] == 'in' and row['rejected']:
        return 'false_rejection'
    if row['valid_response']:
        return 'wrong_supported_intent' if row['scope'] == 'in' else 'wrong_oos_assignment'
    return 'technical_failure'


def load_low(protocol, notebook):
    manifest = low.read(BASELINE / 'manifest.json')
    completion = low.read(BASELINE / 'evaluation_completion.json')
    low.require(low.sha(BASELINE / 'manifest.json') == low.read(BASELINE / 'manifest_hash.json')['sha256'],
                'Low manifest changed.')
    low.require(completion['complete'] and manifest['test_cases'] == protocol['cases'], 'Baseline cases differ.')
    ns = low.namespace(protocol, notebook, BASELINE, manifest['prices'], manifest['client'])
    api = ns['APIRuntime'](manifest['api_profiles'][0]['settings'], 'test')
    records, sources = {}, {}
    for entry in manifest['api_profiles']:
        path = BASELINE / 'test' / manifest['extension_id'] / entry['key'].replace(':', '__') / 'responses.jsonl'
        digest = low.sha(path)
        low.require(digest == completion['profiles'][entry['key']]['responses_sha256'], 'Baseline journal changed.')
        sources[str(path.relative_to(ROOT))] = digest
        rows = []
        with path.open() as stream:
            for line, case in zip(stream, manifest['test_cases'], strict=True):
                row = json.loads(line)
                low.require(all(row[k] == case[k] for k in
                                ('sample_id', 'reference', 'text', 'scope', 'domain', 'partition')), 'Baseline case changed.')
                low.require(row['request'] == api.prepare(ns['messages_for'](case['text'], entry['condition']), entry['condition']),
                            'Baseline request changed.')
                flags = ns['validate_payload'](row.get('raw', ''), **{k: row['diagnostic_flags'][k]
                    for k in ('transport_failure', 'timeout', 'refusal', 'truncated')})
                low.require(all(row[k] == v for k, v in flags.items()), 'Baseline validity changed.')
                score = ns['score_record']({**row, **flags})
                low.require(all(row[k] == score[k] for k in ('success', 'rejected', 'outcome')), 'Baseline score differs.')
                slim = {k: row.get(k) for k in ('sample_id', 'reference', 'text', 'scope', 'domain', 'parsed_intent',
                    'valid_response', 'success', 'rejected', 'outcome', 'failure_category', 'elapsed_s', 'latency_censored')}
                slim['error_category'] = classify(row)
                rows.append(slim)
        frame = pd.DataFrame(rows)
        low.require(frame.sample_id.is_unique, 'Duplicate baseline IDs.')
        records[entry['condition']] = frame
    return records, sources


def frozen_analysis(protocol, notebook):
    names = {'metric_arrays', 'metrics_from_arrays', 'exact_interval', 'stratified_indices', 'ci', 'holm'}
    ns = {'np': np, 'pd': pd, 'beta': beta}
    found = set()
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        for node in ast.parse(''.join(cell['source'])).body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                exec(compile(ast.Module(body=[node], type_ignores=[]), '<frozen-paired-analysis>', 'exec'), ns)
                found.add(node.name)
    high.require(found == names, 'Frozen analysis functions missing.')
    labels = protocol['prompts']['schema']['properties']['intent']['enum'][:-1]
    ns.update(LABELS=labels, K=len(labels), FALLBACK='None_of_the_above', INVALID='<INVALID>')
    return ns


def export_comparison(high_records, protocol, notebook):
    low_records, sources = load_low(protocol, notebook)
    ns = frozen_analysis(protocol, notebook)
    cases = pd.DataFrame(protocol['cases']).query("scope == 'in'").sort_values('sample_id').reset_index(drop=True)
    idx = ns['stratified_indices'](cases.assign(stratum=cases.reference), ns['LABELS'])
    ids = cases.sample_id.tolist()
    manifests = {effort: high.read(folder / 'manifest.json') for effort, folder in [('low', BASELINE), ('high', HIGH)]}
    completions = {effort: high.read(folder / 'evaluation_completion.json') for effort, folder in [('low', BASELINE), ('high', HIGH)]}
    high.require(all(m['test_cases'] == protocol['cases'] for m in manifests.values()), 'High/low cases differ.')
    comparisons, quality, oos, latency, costs, transitions, class_changes, case_changes = [], [], [], [], [], [], [], []
    summary, followups = [], []
    low_examples = pd.read_csv(ROOT / 'results/chapter4/terra_low_diagnosis/illustrative_rejections.csv', keep_default_na=False)
    for condition in high.CONDITIONS:
        frames = {'low': low_records[condition], 'high': high_records[condition]}
        points, boots = {}, {}
        for effort, frame in frames.items():
            folder = BASELINE if effort == 'low' else HIGH
            key = 'api:' + condition
            responses = folder / 'test' / manifests[effort]['extension_id'] / key.replace(':', '__') / 'responses.jsonl'
            sources[str(responses.relative_to(ROOT))] = high.sha(responses)
            ins = frame.set_index('sample_id').loc[ids].reset_index()
            y, pred = ns['metric_arrays'](ins)
            points[effort] = ns['metrics_from_arrays'](y, pred)
            boots[effort] = np.stack([ns['metrics_from_arrays'](y[i], pred[i]) for i in idx])
            evidence = completions[effort]['profiles'][key]
            high.require(np.allclose(points[effort], [evidence[k] for k in ('in_accuracy', 'macro_f1', 'false_rejection')],
                                     rtol=0, atol=1e-12), 'Quality differs from full audit.')
            quality_row = {'condition': condition, 'effort': effort, 'n_in': len(ins), 'correct': int(ins.success.sum())}
            for i, metric in enumerate(('in_accuracy', 'macro_f1', 'false_rejection')):
                quality_row[metric] = float(points[effort][i])
                quality_row[metric + '_ci_low'], quality_row[metric + '_ci_high'] = ns['ci'](boots[effort][:, i])
            quality.append(quality_row)
            for domain in ('pooled', 'banking', 'unrelated', 'uncertain'):
                sub = frame.query("scope == 'oos'")
                if domain != 'pooled':
                    sub = sub[sub.domain == domain]
                n, correct = len(sub), int(sub.rejected.sum())
                lo, hi = ns['exact_interval'](correct, n)
                oos.append({'condition': condition, 'effort': effort, 'domain': domain, 'n': n,
                            'correct_rejections': correct,
                            'wrong_supported_assignments': int((sub.valid_response & ~sub.rejected).sum()),
                            'technical_failures': int((~sub.valid_response).sum()),
                            'recall': correct / n, 'ci_low': lo, 'ci_high': hi, 'sparse_banking': domain == 'banking'})
            for scope, sub in frame.groupby('scope'):
                success = sub[sub.success]
                latency.append({'condition': condition, 'effort': effort, 'scope': scope, 'n': len(sub),
                                'latency_median_s': sub.elapsed_s.median(), 'latency_p95_s': sub.elapsed_s.quantile(.95),
                                'success_latency_median_s': success.elapsed_s.median(),
                                'success_latency_p95_s': success.elapsed_s.quantile(.95),
                                'censored_n': int(sub.latency_censored.sum()),
                                'valid_completion_rate': sub.valid_response.mean()})
            token_rows = []
            with responses.open() as stream:
                for line in stream:
                    r = json.loads(line); usage = r.get('usage') or {}
                    details = usage.get('output_tokens_details') or {}
                    token_rows.append({'input': usage.get('input_tokens'), 'output': usage.get('output_tokens'),
                                       'reasoning': details.get('reasoning_tokens')})
            tokens = pd.DataFrame(token_rows)
            costs.append({'condition': condition, 'effort': effort, 'phase': 'test', 'n_attempts': len(frame),
                          'known_cost_usd_before_tax': evidence['known_cost_usd_before_tax'],
                          'usage_missing_n': evidence['usage_missing_n'],
                          'complete_cost_usd_before_tax': evidence['known_cost_usd_before_tax'] if evidence['usage_missing_n'] == 0 else None,
                          'input_tokens_known': tokens.input.sum(min_count=1), 'output_tokens_including_reasoning_known': tokens.output.sum(min_count=1),
                          'reported_reasoning_tokens_known': tokens.reasoning.sum(min_count=1),
                          'reported_reasoning_median': tokens.reasoning.median(),
                          'zero_reported_reasoning_n': int(tokens.reasoning.eq(0).sum()),
                          'max_output_tokens_observed': tokens.output.max()})
        a = frames['low'].set_index('sample_id').loc[ids]
        b = frames['high'].set_index('sample_id').loc[ids]
        only_high, only_low = int((b.success & ~a.success).sum()), int((a.success & ~b.success).sum())
        n_discordant = only_high + only_low
        row = {'condition': condition, 'n': len(ids), 'low_correct': int(a.success.sum()), 'high_correct': int(b.success.sum()),
               'high_correct_low_wrong': only_high, 'low_correct_high_wrong': only_low,
               'both_correct': int((a.success & b.success).sum()), 'both_wrong': int((~a.success & ~b.success).sum()),
               'p_exact': float(binomtest(min(only_high, only_low), n_discordant, .5).pvalue) if n_discordant else 1.}
        for i, metric in enumerate(('accuracy', 'macro_f1', 'false_rejection')):
            row[metric + '_difference_pp'] = float((points['high'][i] - points['low'][i]) * 100)
            row[metric + '_ci_low_pp'], row[metric + '_ci_high_pp'] = ns['ci']((boots['high'][:, i] - boots['low'][:, i]) * 100)
        comparisons.append(row)
        merged = frames['low'].merge(frames['high'], on='sample_id', suffixes=('_low', '_high'), validate='one_to_one')
        high.require(len(merged) == 4067 and (merged.reference_low == merged.reference_high).all() and
                     (merged.scope_low == merged.scope_high).all(), 'Matched cases differ.')
        for (scope, old, new), sub in merged.groupby(['scope_low', 'error_category_low', 'error_category_high']):
            transitions.append({'condition': condition, 'scope': scope, 'low_category': old, 'high_category': new, 'n': len(sub)})
        for label, sub in merged.query("scope_low == 'in'").groupby('reference_low'):
            class_changes.append({'condition': condition, 'reference': label, 'n': len(sub),
                                  'low_correct': int(sub.success_low.sum()), 'high_correct': int(sub.success_high.sum()),
                                  'correct_change': int(sub.success_high.sum() - sub.success_low.sum()),
                                  'low_false_rejections': int(sub.rejected_low.sum()), 'high_false_rejections': int(sub.rejected_high.sum())})
        for r in merged.to_dict('records'):
            case_changes.append({'condition': condition, 'sample_id': r['sample_id'], 'scope': r['scope_low'],
                'domain': r['domain_low'], 'reference': r['reference_low'], 'text': r['text_low'],
                **{k + '_' + effort: r[k + '_' + effort] for effort in ('low', 'high')
                   for k in ('parsed_intent', 'success', 'error_category')},
                'interpretation_status': 'reference-based descriptive comparison; not human adjudication'})
        examples = low_examples[low_examples.condition == condition]
        for r in examples.to_dict('records'):
            observed = frames['high'].set_index('sample_id').loc[r['sample_id']]
            followups.append({'condition': condition, 'sample_id': r['sample_id'], 'reference': r['reference'], 'text': r['text'],
                              'low_prediction': r['parsed_intent'], 'high_prediction': observed.parsed_intent,
                              'high_category': observed.error_category,
                              'selection': 'fixed illustrative cases from the earlier low diagnosis; descriptive only'})
        summary.append({'condition': condition, 'low_accuracy': points['low'][0], 'high_accuracy': points['high'][0],
                        'accuracy_change_pp': row['accuracy_difference_pp'], 'corrected_by_high': only_high, 'lost_by_high': only_low,
                        'low_false_rejections': int(a.rejected.sum()), 'high_false_rejections': int(b.rejected.sum())})
    comparison = pd.DataFrame(comparisons)
    comparison['p_holm'] = ns['holm'](comparison.p_exact)
    comparison['reject_null_0_05'] = comparison.p_holm < .05
    OUT.mkdir(parents=True, exist_ok=True)
    tables = {'primary_accuracy_comparisons': comparison, 'quality_summary': pd.DataFrame(quality),
              'oos_rejection': pd.DataFrame(oos), 'latency': pd.DataFrame(latency), 'cost_and_tokens': pd.DataFrame(costs),
              'case_comparison': pd.DataFrame(case_changes), 'per_class_changes': pd.DataFrame(class_changes)}
    for name, frame in tables.items():
        frame.to_csv(OUT / (name + '.csv'), index=False)
    for name, rows in [('low_high_summary', summary), ('low_high_error_transitions', transitions),
                       ('previous_low_examples_followup', followups)]:
        pd.DataFrame(rows).to_csv(DIAGNOSIS / (name + '.csv'), index=False)
    metadata = {'generated_at': high.datetime.now(high.timezone.utc).isoformat(), 'inference_requests_sent': 0,
                'script_sha256': high.sha(Path(__file__)), 'high_diagnosis_script_sha256': high.sha(ROOT / 'scripts/diagnose_terra_high.py'),
                'analysis_plan_sha256': high.sha(HIGH / 'ANALYSIS_PLAN.md'), 'analysis_plan_hash_matches_frozen_manifest': True,
                'bootstrap_seed': 42, 'bootstrap_resamples': 2000, 'strata': '77 reference intents',
                'analysis_environment': {'python': platform.python_version(),
                                         **{p: importlib.metadata.version(p) for p in ('numpy', 'pandas', 'scipy')}},
                'difference_direction': 'high minus low', 'holm_family_size': 3,
                'primary_endpoint': 'supported-intent accuracy', 'original_29_test_family_unchanged': True,
                'paired_supported_cases_per_condition': 3080, 'paired_all_scope_cases_per_condition': 4067,
                'source_journals': sources,
                'completion_report_hashes': {effort: high.sha(folder / 'evaluation_completion.json') for effort, folder in [('low', BASELINE), ('high', HIGH)]},
                'limitations': ['Exploratory extension selected after observing low results; no isolated causal claim.',
                                'Unpinned alias, different execution times and unreplicated stochastic outputs.',
                                'Technical failures retained; unknown costs remain null; reasoning included in output.',
                                'Secondary metrics/intervals are descriptive, not additional primary significance tests.'],
                'output_checksums': {p.name: high.sha(p) for p in sorted(OUT.glob('*.csv'))}}
    high.require(metadata['analysis_plan_sha256'] == manifests['high']['analysis_plan_sha256'], 'Pre-high plan changed.')
    (OUT / 'analysis_manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')
    write_reports(comparison, pd.DataFrame(costs), pd.DataFrame(latency), pd.DataFrame(followups))
    diagnosis = high.read(DIAGNOSIS / 'diagnosis.json')
    diagnosis.update(paired_low_sources=sources, comparison_manifest_sha256=high.sha(OUT / 'analysis_manifest.json'),
                     output_checksums={p.name: high.sha(p) for p in sorted(DIAGNOSIS.glob('*.csv'))})
    (DIAGNOSIS / 'diagnosis.json').write_text(json.dumps(diagnosis, indent=2) + '\n')
    print(comparison[['condition', 'accuracy_difference_pp', 'accuracy_ci_low_pp', 'accuracy_ci_high_pp', 'p_holm']].to_string(index=False))


def write_reports(comparison, costs, latency, followups):
    summary = pd.read_csv(DIAGNOSIS / 'summary.csv')
    classes = pd.read_csv(DIAGNOSIS / 'per_class_errors.csv')
    confusions = pd.read_csv(DIAGNOSIS / 'confusion_pairs.csv')
    paired = pd.read_csv(DIAGNOSIS / 'paired_gptoss.csv')
    high_cost = costs[costs.effort == 'high'].known_cost_usd_before_tax.sum()
    low_cost = costs[costs.effort == 'low'].known_cost_usd_before_tax.sum()
    high_reasoning = int(costs[costs.effort == 'high'].reported_reasoning_tokens_known.sum())
    low_reasoning = int(costs[costs.effort == 'low'].reported_reasoning_tokens_known.sum())
    lines = ['# Terra high diagnosis', '', 'Offline descriptive analysis of the completed 2026-10-28 run.', '',
             'All 12,201 high first attempts were checked against the frozen prompts, cases, settings, validator and scoring. '
             'The completed audit independently confirms the metrics. One HTTP 503 is preserved, in prompt-only; '
             'its usage/cost is unknown. No inference, retries, prompt/label edits or human-review completion occurred.', '',
             '| Condition | Correct / 3,080 | False rejections | Wrong intent | Technical failures | Accuracy |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for r in summary.to_dict('records'):
        lines.append(f'| {r["condition"]} | {r["correct"]} | {r["false_rejections"]} | {r["wrong_supported_intents"]} | {r["technical_failures_in"]} | {r["in_accuracy"]:.2%} |')
    lines += ['', '## Did high improve on low?', '',
              '| Condition | Accuracy change, percentage points | Pointwise paired 95% CI | Corrected / lost correct | Holm p |',
              '| --- | ---: | --- | --- | ---: |']
    for r in comparison.to_dict('records'):
        lines.append(f'| {r["condition"]} | {r["accuracy_difference_pp"]:+.3f} | [{r["accuracy_ci_low_pp"]:+.3f}, {r["accuracy_ci_high_pp"]:+.3f}] | {r["high_correct_low_wrong"]} / {r["low_correct_high_wrong"]} | {r["p_holm"]:.4f} |')
    significant = int(comparison.reject_null_0_05.sum())
    lines += ['', f'{significant}/3 accuracy comparisons reject at 0.05 after Holm adjustment across the three planned '
              'exploratory accuracy tests. Small observed differences do not establish equivalence or prove reasoning has no effect. '
              'The original 29-test family is unchanged. Paired intervals use the frozen 2,000-resample, seed-42, '
              'reference-intent-stratified bootstrap; intervals are pointwise, not simultaneous.', '',
              '## Persistent errors', '']
    five = classes[classes.condition == 'five_enforced'].sort_values(['false_rejection', 'reference'], ascending=[False, True]).head(5)
    for r in five.to_dict('records'):
        lines.append(f'- `{r["reference"]}`: {int(r["false_rejection"])}/{int(r["n"])} supported queries falsely rejected in five-example enforced.')
    lines += ['', 'Most frequent wrong-supported-intent confusions in five-example enforced:', '']
    for r in confusions[(confusions.condition == 'five_enforced') & (confusions.prediction != 'None_of_the_above')].sort_values(
            ['n', 'reference', 'prediction'], ascending=[False, True, True]).head(5).to_dict('records'):
        lines.append(f'- `{r["reference"]}` -> `{r["prediction"]}`: {r["n"]} cases.')
    lines += ['', 'Illustrative rejections use exactly the low-diagnosis selection rule: two lowest sample IDs in each '
              'of the five most-rejected classes per condition. They are not a prevalence sample or completed human review. '
              '`previous_low_examples_followup.csv` separately follows all 30 earlier low illustrations without reselecting them. '
              f'Of those fixed condition-case illustrations, {int((followups.high_category == "correct").sum())} become correct, '
              f'{int((followups.high_category == "false_rejection").sum())} remain false rejections. '
              'Ambiguous wording and narrow written definitions remain hypotheses, not evidence of mislabelled references.', '',
              '## Comparison with GPT-OSS medium', '']
    for r in paired.to_dict('records'):
        lines.append(f'- {r["condition"]}: GPT-OSS has {r["net_correct_advantage_gptoss"]} more correct supported answers net; '
                     f'{r["terra_lost_false_rejections"]}/{r["gptoss_correct_terra_wrong"]} cases correct only for GPT-OSS are high false rejections.')
    lines += ['', 'GPT-OSS used its native medium reasoning. Effort labels do not equate computational budgets across models. '
              'These paired counts against GPT-OSS are descriptive and do not add tests to the original primary family.', '',
              '## Tokens, latency and expenditure', '',
              f'Known test expenditure is **USD {high_cost:.6f} high** versus **USD {low_cost:.6f} low** before tax '
              f'({100 * (high_cost / low_cost - 1):.1f}% higher known expenditure). One high and four low attempts have unknown usage; '
              'these are incomplete known-cost totals, not reconciled invoice totals. Pilots are excluded. '
              'Reasoning tokens are already included in output. '
              f'High reports {high_reasoning:,} reasoning tokens on usage-known requests versus {low_reasoning:,} for low '
              f'({high_reasoning / low_reasoning:.2f} times as many). More reported reasoning did occur, '
              'without a clear accuracy improvement in these runs.', '',
              '| Condition | Low median latency, supported seconds | High median latency, supported seconds |',
              '| --- | ---: | ---: |']
    for condition in high.CONDITIONS:
        sub = latency[(latency.condition == condition) & (latency.scope == 'in')].set_index('effort')
        lines.append(f'| {condition} | {sub.loc["low", "latency_median_s"]:.3f} | {sub.loc["high", "latency_median_s"]:.3f} |')
    lines += ['', 'Reported reasoning token summaries are in `reported_reasoning_by_outcome.csv`; cross-effort token totals '
              'and observed maximum output lengths are in `../terra_reasoning_comparison/cost_and_tokens.csv`. '
              'Token reports do not expose internal reasoning. Timing describes different sequential API executions, not controlled throughput.', '',
              '## Interpretation and files', '',
              'The observed high-minus-low differences are small. This experiment does not show a clear accuracy gain '
              'from high under the frozen configuration, and it does not establish equivalent models or label errors. '
              'The extension was chosen after inspecting low test results; alias/date/provider/stochastic effects remain possible. '
              'Banking OOS has only 24 cases. All labels, prompts and original runs remain unchanged.', '',
              '- `summary.csv`: error accounting and reported reasoning counts.',
              '- `per_class_errors.csv`, `confusion_pairs.csv`: class counts and valid wrong predictions.',
              '- `illustrative_rejections.csv`: deterministic examples, not human adjudication.',
              '- `paired_gptoss.csv`, `condition_changes.csv`: matched GPT-OSS and within-high condition changes.',
              '- `reported_reasoning_by_outcome.csv`: provider-reported reasoning by scope/outcome.',
              '- `low_high_summary.csv`, `low_high_error_transitions.csv`, `previous_low_examples_followup.csv`: descriptive low/high comparison.',
              '- `diagnosis.json`, `diagnosis_execution.log`: sources, hashes and offline verification.', '',
              'Formal paired tables and provenance: `../terra_reasoning_comparison/`. Reproduce all exports offline:', '',
              '```bash', 'ma_env/bin/python scripts/diagnose_terra_high.py', '```', '']
    (DIAGNOSIS / 'REPORT.md').write_text('\n'.join(lines))
    (OUT / 'REPORT.md').write_text('\n'.join(['# Exploratory Terra high-minus-low comparison', '',
        'See `../terra_high_diagnosis/REPORT.md` for the interpreted results and limits.', '',
        '`primary_accuracy_comparisons.csv` implements the pre-high plan: three paired exact McNemar tests, '
        'Holm across three, with paired pointwise 95% bootstrap intervals (2,000 resamples, seed 42). '
        'The direction is high minus low. No original 29-comparison table was changed.', '',
        '`quality_summary.csv`, `oos_rejection.csv`, `latency.csv`, `cost_and_tokens.csv` contain absolute '
        'metrics and secondary descriptive outcomes; `case_comparison.csv` preserves all 12,201 matched '
        'condition-case outcomes and `per_class_changes.csv` the 77 class results per condition. '
        'Known costs exclude pilots, retain missing bills as unknown, and include reasoning within output.', '',
        '`analysis_manifest.json` records frozen-function provenance, source hashes and numerical output checksums. '
        'No API requests are made by this analysis. New qualitative interpretations require human review.', '']))


if __name__ == '__main__':
    try:
        from scripts.diagnose_terra_high import diagnose
    except ModuleNotFoundError:
        from diagnose_terra_high import diagnose
    records, protocol, notebook = diagnose()
    export_comparison(records, protocol, notebook)
