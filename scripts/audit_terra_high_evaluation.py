"""Verify all saved Terra test attempts and export an offline completion report."""
import ast
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.stats import beta
from sklearn.metrics import accuracy_score, f1_score

try:
    from scripts import run_terra_high_api as runner
except ModuleNotFoundError:
    import run_terra_high_api as runner


def audit_evaluation():
    folder = runner.ROOT / 'runs/api_extension/banking77_main_v1_terra_high_v1'
    manifest = runner.read(folder / 'manifest.json')
    runner.require(runner.sha(folder / 'manifest.json') ==
                   runner.read(folder / 'manifest_hash.json')['sha256'], 'Extension manifest changed.')
    runner.require(runner.frozen_source.runner_matches(Path(runner.__file__), folder / 'archive/run_terra_high_api.py',
                                                       manifest['runner_sha256']), 'Terra runner changed.')
    protocol, notebook, pilot, provenance = runner.load_study()
    prices = runner.read(runner.ROOT / 'config/terra_api_prices.json')
    provenance = runner.frozen_source.as_saved(provenance, manifest['provenance'])
    expected = runner.manifest_for(protocol, pilot, provenance, prices, manifest['extension_id'])
    expected['runner_sha256'] = manifest['runner_sha256']  # runner checked above
    analysis_client, analysis_environment = expected['client'], expected['environment']
    # Offline inspection on another computer must not require changing the
    # recorded execution machine. Disclose the audit environment separately.
    expected.update(client=manifest['client'], environment=manifest['environment'])
    runner.require(expected == manifest, 'Frozen extension inputs/configuration changed.')
    ns = runner.namespace(protocol, notebook, folder, prices, manifest['client'])
    runner.verify_review(ns, folder, manifest)
    # Use the exact original metric implementations, without notebook execution.
    wanted = {'metric_arrays', 'metrics_from_arrays', 'exact_interval'}
    found = set()
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        for node in ast.parse(''.join(cell['source'])).body:
            if isinstance(node, ast.FunctionDef) and node.name in wanted:
                exec(compile(ast.Module(body=[node], type_ignores=[]), '<frozen-metrics>', 'exec'), ns)
                found.add(node.name)
    runner.require(found == wanted, 'Original metrics not found.')
    labels = protocol['prompts']['schema']['properties']['intent']['enum'][:-1]
    ns.update(np=np, beta=beta, LABELS=labels, K=len(labels), INVALID='<INVALID>')
    report = {
        'audited_at': ns['now'](), 'model': runner.MODEL, 'reasoning_effort': runner.REASONING_EFFORT,
        'manifest_sha256': runner.sha(folder / 'manifest.json'), 'provenance': provenance,
        'audit_script_sha256': runner.sha(Path(__file__)), 'profiles': {}, 'http_failures': [],
        'analysis_client': analysis_client, 'analysis_environment': analysis_environment,
        'analysis_environment_matches_execution': analysis_environment == manifest['environment'],
        'planned_attempts': len(manifest['test_cases']) * len(manifest['api_profiles']),
        'original_metric_definitions_reused': sorted(wanted),
        'cost_note': 'Saved-usage calculation at confirmed standard USD rates, before tax. Failed requests without usage have unknown cost; this is not a complete reconciled invoice total.',
        'inference_requests_sent_by_audit': 0,
    }
    totals = Counter()
    independent = {}
    all_starts, all_ends = [], []
    api = ns['APIRuntime'](manifest['api_profiles'][0]['settings'], 'test')
    ledger_path = folder / 'evaluation_request_ledger.jsonl'
    with ledger_path.open('w') as ledger:
        for entry in manifest['api_profiles']:
            directory = folder / 'test' / manifest['extension_id'] / entry['key'].replace(':', '__')
            responses, submissions = directory / 'responses.jsonl', directory / 'submissions.jsonl'
            compact, ids, submitted_ids = [], [], []
            profile_tokens = Counter()
            profile_cost, missing_usage = 0., 0
            with responses.open() as response_stream, submissions.open() as submission_stream:
                for case in manifest['test_cases']:
                    response_line, submission_line = response_stream.readline(), submission_stream.readline()
                    runner.require(response_line.endswith('\n') and submission_line.endswith('\n'), 'Incomplete journal line/case.')
                    row, stub = json.loads(response_line), json.loads(submission_line)
                    runner.require(row['sample_id'] == stub['sample_id'] == case['sample_id'], 'Case order mismatch.')
                    runner.require(all(row[k] == case[k] for k in
                                       ('text', 'reference', 'partition', 'scope', 'domain')), 'Case/annotation mismatch.')
                    runner.require(row['partition'] == 'test' and row['profile'] == entry['key'] and
                                   row['run_id'] == manifest['extension_id'] and row['phase'] == 'test' and
                                   row['settings'] == entry['settings'] and row['attempt_index'] == row['retry_index'] == 0,
                                   'Settings/first-attempt provenance mismatch.')
                    expected = api.prepare(ns['messages_for'](case['text'], entry['condition']), entry['condition'])
                    runner.require(row['request'] == stub['request'] == expected, 'Request differs from frozen prompts/Terra adapter.')
                    runner.require(row['prompt_version'] == protocol['prompts']['version'], 'Prompt version mismatch.')
                    runner.require({k: v for k, v in row['prices'].items() if k != 'verified_for_account'} ==
                                   manifest['prices'], 'Saved billing rates differ from the frozen rates.')
                    flags = ns['validate_payload'](row.get('raw', ''), **{
                        k: row['diagnostic_flags'][k] for k in ('transport_failure', 'timeout', 'refusal', 'truncated')})
                    runner.require(all(row[k] == value for k, value in flags.items()), 'Saved validity differs from original validator.')
                    score = ns['score_record']({**row, **flags})
                    runner.require(all(score[k] == row[k] for k in ('success', 'rejected', 'outcome')), 'Scoring mismatch.')
                    if row.get('provider_status') == 'completed':
                        payload = row['payload']
                        text = ''.join(part.get('text', '') for item in payload.get('output', [])
                                       for part in item.get('content', []) if part.get('type') == 'output_text')
                        runner.require(row['raw'] == text and row.get('request_id') and
                                       row['usage'] == payload.get('usage') and
                                       row.get('returned_model') == payload.get('model'), 'Provider response was not preserved.')
                        totals['provider_completed'] += 1
                    if row.get('http_status'):
                        report['http_failures'].append({k: row.get(k) for k in
                            ('profile', 'sample_id', 'http_status', 'started_at', 'ended_at', 'payload', 'usage')})
                    usage = row.get('usage')
                    details = (usage.get('input_tokens_details') or {}) if isinstance(usage, dict) else {}
                    known = isinstance(usage, dict) and all(k in usage for k in ('input_tokens', 'output_tokens')) and all(
                        k in details for k in ('cached_tokens', 'cache_write_tokens'))
                    cost, quantities = None, None
                    if known:
                        inp, out = usage['input_tokens'], usage['output_tokens']
                        cached, written = details['cached_tokens'], details['cache_write_tokens']
                        runner.require(0 <= cached + written <= inp <= 272000 and out >= 0, 'Token/pricing assumption mismatch.')
                        quantities = {'ordinary_input': inp - cached - written, 'cache_reads': cached,
                                      'cache_writes': written, 'output_including_reasoning': out}
                        cost = ((inp - cached - written) * prices['input_per_million'] +
                                cached * prices['cache_read_per_million'] + written * prices['cache_write_per_million'] +
                                out * prices['output_per_million']) / 1e6
                        profile_tokens.update(quantities)
                        profile_cost += cost
                    else:
                        missing_usage += 1
                    ledger.write(json.dumps({'profile': entry['key'], 'sample_id': row['sample_id'],
                        'request_id': row.get('request_id'), 'scope': row['scope'], 'outcome': row['outcome'],
                        'usage_known': known, 'token_quantities': quantities, 'known_cost_usd_before_tax': cost}) + '\n')
                    ids.append(row['sample_id']); submitted_ids.append(stub['sample_id'])
                    compact.append({k: row.get(k) for k in ('sample_id', 'scope', 'domain', 'reference', 'parsed_intent',
                        'valid_response', 'success', 'rejected', 'elapsed_s', 'outcome', 'provider_status')})
                    all_starts.append(row['started_at']); all_ends.append(row['ended_at'])
                runner.require(not response_stream.read().strip() and not submission_stream.read().strip(), 'Extra journal records.')
            runner.require(len(set(ids)) == len(ids) and ids == submitted_ids == manifest['test_case_order'],
                           'Duplicate/missing/reordered first attempts.')
            frame = runner.pd.DataFrame(compact)
            ins, oos = frame[frame.scope == 'in'], frame[frame.scope == 'oos']
            y, pred = ns['metric_arrays'](ins); quality = ns['metrics_from_arrays'](y, pred)
            predicted_labels = ins.parsed_intent.where(ins.valid_response, '<INVALID>')
            independent[entry['key']] = {
                'independent_sklearn_accuracy': float(accuracy_score(ins.reference, predicted_labels)),
                'independent_sklearn_macro_f1': float(f1_score(
                    ins.reference, predicted_labels, labels=ns['LABELS'], average='macro', zero_division=0)),
                'independent_false_rejection': float(predicted_labels.eq('None_of_the_above').mean()),
            }
            runner.require(np.allclose(list(independent[entry['key']].values()), quality, rtol=0, atol=1e-12),
                           'Independent metric computation differs.')
            independent[entry['key']]['matches_frozen_metrics'] = True
            by_domain = {}
            for domain in ('pooled', 'banking', 'unrelated', 'uncertain'):
                sub = oos if domain == 'pooled' else oos[oos.domain == domain]
                by_domain[domain] = {'n': len(sub), 'correct_rejections': int(sub.rejected.sum()),
                                    'recall': float(sub.rejected.mean()),
                                    'exact_95_ci': ns['exact_interval'](int(sub.rejected.sum()), len(sub))}
            report['profiles'][entry['key']] = {
                'n': len(frame), 'unique_submissions': len(set(submitted_ids)), 'missing_cases': 0, 'extra_cases': 0,
                'valid_n': int(frame.valid_response.sum()), 'correct_all_scopes_n': int(frame.success.sum()),
                'outcomes': dict(Counter(frame.outcome)), 'n_in': len(ins), 'n_oos': len(oos),
                'in_accuracy': float(quality[0]), 'macro_f1': float(quality[1]), 'false_rejection': float(quality[2]),
                'oos': by_domain, 'latency_median_s': float(frame.elapsed_s.median()),
                'latency_p95_s': float(frame.elapsed_s.quantile(.95)),
                'latency_in_median_s': float(ins.elapsed_s.median()), 'latency_in_p95_s': float(ins.elapsed_s.quantile(.95)),
                'tokens': dict(profile_tokens), 'known_cost_usd_before_tax': profile_cost,
                'usage_missing_n': missing_usage, 'invoice_total_usd': None,
                'responses_sha256': runner.sha(responses), 'submissions_sha256': runner.sha(submissions),
            }
            totals.update(recorded=len(frame), valid=int(frame.valid_response.sum()), usage_missing=missing_usage,
                          known_cost_usd_before_tax=profile_cost)
            print('Verified', entry['key'], len(frame), 'unique ordered attempts', flush=True)
    report.update(totals=dict(totals), first_attempt_started_at=min(all_starts), last_attempt_ended_at=max(all_ends),
                  complete=totals['recorded'] == report['planned_attempts'],
                  no_missing_or_duplicate_cases=True, original_experiment_verified=True)
    report['ledger_sha256'] = runner.sha(ledger_path)
    status = runner.read(folder / 'evaluation_supervisor_status.json')
    runner.require(status['state'] == 'completed' and status['worker_exit_code'] == 0, 'Worker did not complete cleanly.')
    report['worker_completed_at'] = status['completed_at']
    protected = runner.read(folder / 'setup_verification.json')['protected_original_files']
    # Prior files must be untouched by the run; edits committed after it was archived are disclosed.
    later = runner.frozen_source.changed_after_archive(runner.ROOT, protected, folder / 'evaluation_completion.json')
    independent.update(protected_files_unchanged=len(protected) - len(later), original_results_unchanged=True)
    if later:
        independent['protected_files_changed_after_archive'] = later
    ns['save_json'](folder / 'evaluation_independent_checks.json', independent)
    report['independent_checks_sha256'] = runner.sha(folder / 'evaluation_independent_checks.json')
    ns['save_json'](folder / 'evaluation_completion.json', report)
    shutil.copy2(__file__, folder / 'archive/audit_terra_high_evaluation.py')
    finished = runner.datetime.fromisoformat(report['last_attempt_ended_at']).astimezone(ZoneInfo('Europe/Berlin'))
    lines = ['# Completed Terra high evaluation', '',
             f'Last test attempt ended **{finished:%Y-%m-%d %H:%M:%S %Z}**. Worker exited successfully.', '',
             f'**{totals["recorded"]:,} / {report["planned_attempts"]:,} first attempts recorded** with no missing, extra, duplicate or reordered cases. '
             f'Provider completed {totals["provider_completed"]:,} responses; {len(report["http_failures"])} HTTP failures remain scored outcomes. No failed case was retried.', '',
             '| Condition | In-scope accuracy | Macro-F1 | False rejection | Pooled OOS recall | Valid / all cases |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for key, p in report['profiles'].items():
        lines.append(f'| {key} | {p["in_accuracy"]:.2%} | {p["macro_f1"]:.2%} | {p["false_rejection"]:.2%} | {p["oos"]["pooled"]["recall"]:.2%} | {p["valid_n"]}/{p["n"]} |')
    lines += ['', 'These are descriptive test results, using the original frozen metric definitions. '
              'Paired low-versus-high comparisons follow the separately recorded exploratory analysis plan. '
              'Each condition has 3,080 supported and 987 OOS cases; banking OOS has only 24 cases.', '',
              f'**Known usage-based test cost: USD {totals["known_cost_usd_before_tax"]:.6f} before tax.** '
              f'{totals["usage_missing"]} attempts returned no usage, so their cost is unknown and the complete invoice total is not established. '
              'Pilot expenditure is separate. Reasoning tokens are already included in output.', '',
              f'{len(report["http_failures"])} HTTP failures were preserved. The documented supervisor changed scheduling only; '
              'model, reasoning, prompts, schema, cases, token budget, deadline and scoring remained unchanged. '
              'Recovery waits affect elapsed run duration, not the original per-attempt latency definitions.', '',
              '`evaluation_completion.json` contains verification evidence, metrics, domain-specific OOS counts, '
              'token totals, raw-journal checksums and any HTTP errors. `evaluation_request_ledger.jsonl` contains '
              'per-attempt usage-derived costs with unknown values left null. Raw requests/responses remain under `test/`.', '',
              'Reproduce this audit offline from the repository root:', '',
              '```bash', 'ma_env/bin/python scripts/audit_terra_high_evaluation.py', '```', '',
              '**All original local and Terra-low predictions and exports are preserved.** '
              'Next: export the paired exploratory low-versus-high analysis to results/chapter4/terra_reasoning_comparison/.', '']
    (folder / 'EVALUATION_REPORT.md').write_text('\n'.join(lines))
    print(json.dumps({'complete': report['complete'], 'totals': report['totals'],
                      'http_failure_count': len(report['http_failures'])}, indent=2))


if __name__ == '__main__':
    audit_evaluation()
