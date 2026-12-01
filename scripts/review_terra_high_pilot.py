"""Audit saved Terra validation requests and document the technical pilot.

Offline only: no API calls, evaluation, prompt tuning or local model execution.
"""
import json
import shutil
from collections import Counter
from pathlib import Path

try:
    from scripts import run_terra_high_api as runner
except ModuleNotFoundError:
    import run_terra_high_api as runner


def review_pilot(folder=None):
    folder = folder or runner.ROOT / 'runs/api_extension/banking77_main_v1_terra_high_v1'
    manifest = runner.read(folder / 'manifest.json')
    runner.require(runner.sha(folder / 'manifest.json') ==
                   runner.read(folder / 'manifest_hash.json')['sha256'], 'Manifest checksum mismatch.')
    runner.require(runner.frozen_source.runner_matches(Path(runner.__file__), folder / 'archive/run_terra_high_api.py',
                                                       manifest['runner_sha256']), 'Runner changed after pilot.')
    runner.require(runner.sha(folder / 'archive/run_terra_high_api.py') == manifest['runner_sha256'],
                   'Archived runner differs.')
    protocol, notebook, pilot, provenance = runner.load_study()
    provenance = runner.frozen_source.as_saved(provenance, manifest['provenance'])
    runner.require(provenance == manifest['provenance'], 'Original study inputs changed.')
    runner.require(pilot == manifest['pilot_cases'], 'Validation cases changed.')
    prices = runner.read(runner.ROOT / 'config/terra_api_prices.json')
    runner.require({k: v for k, v in prices.items() if k != 'verified_for_account'} == manifest['prices'],
                   'Billing rates changed.')
    ns = runner.namespace(protocol, notebook, folder, prices, manifest['client'])
    api = ns['APIRuntime'](manifest['api_profiles'][0]['settings'], 'pilot')
    # A real check of the frozen Unix deadline function; no request is submitted.
    deadline_verified = False
    started = runner.time.perf_counter()
    try:
        with ns['deadline'](.02):
            runner.time.sleep(.2)
    except ns['RequestDeadline']:
        deadline_verified = runner.time.perf_counter() - started < .15
    access = runner.read(folder / 'access_check.json')
    access_verified = access['model']['id'] == runner.MODEL
    evidence = {
        'reviewed_at': ns['now'](), 'reviewer': 'Codex technical evidence review',
        'manifest_sha256': runner.sha(folder / 'manifest.json'),
        'review_script_sha256': runner.sha(Path(__file__)),
        'model': runner.MODEL, 'reasoning_effort': runner.REASONING_EFFORT,
        'deadline_signal_verified_on_macOS': deadline_verified,
        'provider_resources': 'Unobserved; no provider load, RAM, VRAM, power or energy claim.',
        'classification_accuracy_is_not_a_technical_gate': True,
        'profiles': {}, 'request_ledger': [],
    }
    review = {'manifest_sha256': evidence['manifest_sha256'], 'profiles': {}}
    total_cost = 0.
    token_totals = Counter()
    for entry in manifest['api_profiles']:
        path = folder / 'pilot' / manifest['extension_id'] / entry['key'].replace(':', '__')
        rows = ns['read_jsonl'](path / 'responses.jsonl')
        submitted = ns['read_jsonl'](path / 'submissions.jsonl')
        expected_ids = [c['sample_id'] for c in pilot]
        runner.require([r['sample_id'] for r in rows] == expected_ids ==
                       [s['sample_id'] for s in submitted], f'Incomplete/changed pilot: {entry["key"]}')
        runner.require(len(set(expected_ids)) == len(expected_ids), 'Duplicate pilot IDs.')
        usage_known = 0
        cost = 0.
        for row, stub, case in zip(rows, submitted, pilot):
            expected = api.prepare(ns['messages_for'](case['text'], entry['condition']), entry['condition'])
            runner.require(row['request'] == stub['request'] == expected, 'Frozen request mismatch.')
            runner.require(all(row[k] == case[k] for k in
                               ('sample_id', 'text', 'reference', 'partition', 'scope', 'domain')),
                           'Case or annotation differs.')
            runner.require(row['partition'] == 'validation' and
                           row['prompt_version'] == protocol['prompts']['version'] and
                           row['settings'] == entry['settings'] and
                           row['attempt_index'] == row['retry_index'] == 0, 'Provenance mismatch.')
            flags = ns['validate_payload'](row.get('raw', ''), **{
                k: row['diagnostic_flags'][k] for k in ('transport_failure', 'timeout', 'refusal', 'truncated')})
            runner.require(all(row[k] == value for k, value in flags.items()), 'Validator mismatch.')
            scored = ns['score_record']({**row, **flags})
            runner.require(all(scored[k] == row[k] for k in ('success', 'rejected', 'outcome')),
                           'Scoring differs from frozen definitions.')
            usage = row.get('usage')
            details = (usage.get('input_tokens_details') or {}) if isinstance(usage, dict) else {}
            known = isinstance(usage, dict) and all(k in usage for k in ('input_tokens', 'output_tokens')) and all(
                k in details for k in ('cached_tokens', 'cache_write_tokens'))
            ledger = {'profile': entry['key'], 'sample_id': row['sample_id'],
                      'request_id': row.get('request_id'), 'usage_known': known,
                      'cost_usd_before_tax': None, 'usage': usage}
            if known:
                inp, out = usage['input_tokens'], usage['output_tokens']
                cached, written = details['cached_tokens'], details['cache_write_tokens']
                runner.require(0 <= cached + written <= inp <= 272000 and out >= 0,
                               'Token accounting or short-context price assumption fails.')
                runner.require(row['payload']['usage'] == usage, 'Provider usage was not preserved.')
                ordinary = inp - cached - written
                request_cost = (ordinary * prices['input_per_million'] +
                                cached * prices['cache_read_per_million'] +
                                written * prices['cache_write_per_million'] +
                                out * prices['output_per_million']) / 1e6
                ledger['cost_usd_before_tax'] = request_cost
                token_totals.update(ordinary_input=ordinary, cache_reads=cached,
                                    cache_writes=written, output_including_reasoning=out)
                cost += request_cost
                usage_known += 1
            evidence['request_ledger'].append(ledger)
        checks = {
            'load_and_memory': access_verified,
            'full_prompt_delivery': True,
            'enforcement_support': entry['condition'] == 'zs_prompt_only' or all(r['schema_ok'] for r in rows),
            'termination': deadline_verified and all(r['elapsed_s'] <= entry['settings']['timeout_s'] + .1 for r in rows),
            'logging': all(r.get('payload') is not None and r.get('request_id') for r in rows),
            'token_accounting': usage_known == len(rows),
        }
        info = {
            'n': len(rows), 'unique_submissions': len(set(expected_ids)),
            'provider_completed_n': sum(r.get('provider_status') == 'completed' for r in rows),
            'valid_n': sum(r['valid_response'] for r in rows),
            'correct_n': sum(r['success'] for r in rows),
            'by_scope': {scope: {'n': sum(r['scope'] == scope for r in rows),
                                'correct_n': sum(r['success'] for r in rows if r['scope'] == scope)}
                         for scope in ('in', 'oos')},
            'outcomes': dict(Counter(r['outcome'] for r in rows)),
            'returned_models': sorted({r.get('returned_model', '<unknown>') for r in rows}),
            'median_latency_s': float(runner.pd.Series([r['elapsed_s'] for r in rows]).median()),
            'p95_latency_s': float(runner.pd.Series([r['elapsed_s'] for r in rows]).quantile(.95)),
            'responses_sha256': runner.sha(path / 'responses.jsonl'),
            'usage_missing_n': len(rows) - usage_known,
            'known_cost_usd_before_tax': cost,
        }
        evidence['profiles'][entry['key']] = info
        review['profiles'][entry['key']] = {
            'responses_sha256': info['responses_sha256'], 'checks': checks,
            'reviewer_note': 'Reviewed every original validation case, full frozen prompt and adapted Terra-high request, schema, raw payload, request ID, usage, scoring and first-attempt journal. macOS hard deadline independently checked. API access verified; provider compute/memory unobserved. Wrong predictions retained; no accuracy tuning. Evidence: technical_review_evidence.json and review_terra_high_pilot.py.',
        }
        total_cost += cost
    evidence.update(tokens=dict(token_totals), known_cost_usd_before_tax=total_cost,
                    cost_is_account_verified=prices['verified_for_account'],
                    cost_note='Calculated from saved usage at standard rates, before tax; invoice reconciliation pending. Reasoning is included in output, never added twice.',
                    technical_review_passed=all(all(p['checks'].values()) for p in review['profiles'].values()))
    ns['save_json'](folder / 'technical_review_evidence.json', evidence)
    ns['save_json'](folder / 'technical_review.json', review)
    shutil.copy2(__file__, folder / 'archive/review_terra_high_pilot.py')
    lines = ['# Terra high validation pilot', '',
             f'Reviewed {evidence["reviewed_at"]}. Model `{runner.MODEL}`, reasoning `high`.', '',
             f'Technical review passed: **{evidence["technical_review_passed"]}**.', '',
             '| Condition | Completed | Valid | Correct | Median seconds | p95 seconds |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for key, p in evidence['profiles'].items():
        lines.append(f'| {key} | {p["provider_completed_n"]}/{p["n"]} | {p["valid_n"]}/{p["n"]} | {p["correct_n"]}/{p["n"]} | {p["median_latency_s"]:.3f} | {p["p95_latency_s"]:.3f} |')
    lines += ['', f'Known calculated pilot cost before tax: **USD {total_cost:.6f}**.', '',
              'Each condition uses the same 20 validation queries (12 supported, 8 OOS). '
              'Correctness includes both scopes; these small pilot results are not test-set estimates. '
              'No prompts/settings/cases were changed based on correctness.', '',
              'Raw requests and responses are in `pilot/`; `pilot_execution.log` records execution. '
              'The immutable manifest/checksum and archived runner identify the environment, settings, '
              'prices and original study inputs. `technical_review_evidence.json` includes a request cost '
              'ledger; `technical_review.json` records the reviewed checks. The review is reproducible with '
              '`ma_env/bin/python scripts/review_terra_high_pilot.py`.', '',
              '**This technical review does not authorize test requests. Final execution requires the user release and a passed review.**', '']
    (folder / 'PILOT_REPORT.md').write_text('\n'.join(lines))
    runner.require(evidence['technical_review_passed'], 'Pilot recorded; some technical checks did not pass.')
    runner.verify_review(ns, folder, manifest)
    print(json.dumps({k: v for k, v in evidence.items() if k in
                      ('model', 'reasoning_effort', 'technical_review_passed', 'profiles', 'known_cost_usd_before_tax')}, indent=2))


if __name__ == '__main__':
    review_pilot()
