"""Evaluate the human-reviewed synthetic banking OOS set with the frozen study configurations.

The 98 approved rows of data/synthetic_banking_oos_v4 are scored as out of scope
(reference None_of_the_above) by the frozen prompts, validator, scorer and
runtimes. Every prior study artifact is preserved; records are written only under
runs/synthetic_oos/<extension id>/.

Stages:
  check       offline: verify inputs, build cases and requests, print counts; no model calls
  local       university GPU server: full frozen verification, then 9 local models x 3
              conditions and 3 encoder seeds through the frozen run_condition()
  terra_low   Terra (low reasoning) API through the completed Terra-low transport
  terra_high  Terra (high reasoning) API through the completed Terra-high transport
  analyse     offline: OOS rejection tables beside the frozen banking-OOS subset

API stages also require a direct user release recorded in execution_hold.json.
"""
import argparse
import csv
import fcntl
import hashlib
import importlib
import json
import os
import platform
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # import the Terra runners as scripts.*
EXT_ID = 'banking77_main_v1_synthetic_banking_oos_v4'
DATASET = 'data/synthetic_banking_oos_v4'
PARTITION = 'synthetic_banking_oos_v4'
FALLBACK = 'None_of_the_above'
PHASE = f'synthetic_oos/{EXT_ID}'
API_GROUPS = {'terra_low': ('run_terra_api', 'banking77_main_v1_terra_low_v1'),
              'terra_high': ('run_terra_high_api', 'banking77_main_v1_terra_high_v1')}
GROUPS = ('local', *API_GROUPS)
CHECKS = ('load_and_memory', 'full_prompt_delivery', 'enforcement_support',
          'termination', 'logging', 'token_accounting')


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def read_jsonl(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def now():
    return datetime.now(timezone.utc).isoformat()


def folder(root=ROOT, phase=PHASE):
    """Run folder; phase is relative to runs/ (a reproduction uses runs/reproduction/<id>/...)."""
    return root / 'runs' / phase


def csv_rows(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def load_cases(root=ROOT):
    """Approved rows only, tied by checksum to the reviewed candidate/proposal files."""
    base = root / DATASET
    review = read(base / 'human_review_manifest.json')
    require(sha(base / 'human_review.csv') == review['file_sha256'], 'human_review.csv changed after export.')
    for item in review['reviewed_files']:
        require(sha(root / item['path']) == item['sha256'], f'Reviewed file changed: {item["path"]}')
    candidates = {r['sample_id']: r['text'] for r in csv_rows(base / 'candidates.csv')}
    proposals = {r['sample_id']: r for r in csv_rows(base / 'proposals.csv')}
    reviews = csv_rows(base / 'human_review.csv')
    require(len(candidates) == len(reviews) == 100 and set(candidates) == set(proposals)
            == {r['sample_id'] for r in reviews}, 'Candidate, proposal and review IDs differ.')
    cases = []
    for r in reviews:
        require(r['text'] == candidates[r['sample_id']], f'Review text differs: {r["sample_id"]}')
        require(r['decision'] in ('approved', 'rejected'), f'Undecided row: {r["sample_id"]}')
        if r['decision'] != 'approved':
            continue
        p = proposals[r['sample_id']]
        require(p['proposed_scope_status'] == 'clearly_unsupported' and p['proposed_domain_relation'] == 'banking',
                f'Unexpected proposal labels: {r["sample_id"]}')
        cases.append({'sample_id': r['sample_id'], 'text': r['text'], 'reference': FALLBACK,
                      'source_partition': PARTITION, 'partition': PARTITION, 'scope': 'oos', 'domain': 'banking',
                      'scope_status': 'clearly_unsupported', 'domain_relation': 'banking',
                      'nearest_intent': p['nearest_intent'], 'unsupported_service': p['unsupported_service'],
                      'review_status': 'human_reviewed', 'decision': 'approved'})
    require(len(cases) == review['disposition']['usable_count'], 'Approved count differs from the recorded disposition.')
    # Same seeded shuffle convention as the frozen CASE_ORDER.
    order = random.Random(42).sample(sorted(c['sample_id'] for c in cases), len(cases))
    by_id = {c['sample_id']: c for c in cases}
    return [by_id[i] for i in order], {
        'dataset': DATASET, 'human_review_sha256': review['file_sha256'],
        'human_review_manifest_sha256': sha(base / 'human_review_manifest.json'),
        'reviewed_files': review['reviewed_files'], 'excluded': review['rejected']}


def parent(root=ROOT):
    """Frozen protocol, notebook code and prompt checks that also hold off the GPU server."""
    terra = importlib.import_module('scripts.run_terra_high_api')
    protocol, notebook, _, provenance = terra.load_study(root)
    return protocol, notebook, provenance


def check_cases_against_protocol(cases, protocol):
    frozen_ids = set(protocol['case_order'])
    frozen_text = {' '.join(c['text'].lower().split()) for c in protocol['cases']}
    require(not frozen_ids & {c['sample_id'] for c in cases}, 'Synthetic IDs collide with frozen test IDs.')
    require(not frozen_text & {' '.join(c['text'].lower().split()) for c in cases},
            'A synthetic query duplicates a frozen test query.')


def local_profiles(protocol):
    return [p for p in protocol['profiles']
            if p['model_id'] != 'api' and p['status'] == 'executable' and p['supported']]


def manifest_for(group, protocol, provenance, cases, case_source, profiles, extra=None):
    return {
        'extension_id': EXT_ID, 'group': group, 'parent_study_id': protocol['study_id'],
        'purpose': 'Additional banking-related OOS evaluation on human-reviewed synthetic queries; '
                   'reported separately from, and never merged into, the frozen test results.',
        'parent_protocol_sha256': provenance['parent_protocol_sha256'],
        'notebook_code_sha256': protocol['hashes']['empirical_chapter4.ipynb:code'],
        'prompt_version': protocol['prompts']['version'], 'runner_sha256': sha(Path(__file__)),
        'cases_source': case_source, 'case_order': [c['sample_id'] for c in cases], 'cases': cases,
        'profiles': profiles, **(extra or {}),
        'limits': ['Queries were generated by Claude Opus 5.5, a model outside the evaluated roster.',
                   'One human reviewer; 2 of 100 candidates were rejected and excluded without replacement.',
                   'All rows are banking-related OOS; no in-scope rows, so false rejection is not measured here.'],
    }


def client():
    return {'host': platform.node(), 'platform': platform.platform(), 'python': sys.version}


def verify_or_save_manifest(path, expected):
    if path.exists():
        require(sha(path) == read(path.with_name('manifest_hash.json'))['sha256'], 'Manifest checksum mismatch.')
        require(read(path) == expected, 'Inputs, settings or machine changed since this group started. '
                                        'Preserve the folder and use a new extension ID.')
    else:
        require(not any(path.parent.glob('**/submissions.jsonl')), 'Journals exist without a manifest; inspect them.')
        archive = path.parent / 'archive'
        archive.mkdir(parents=True, exist_ok=True)
        (archive / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
        save_json(path, expected)
        save_json(path.with_name('manifest_hash.json'), {'sha256': sha(path)})


def require_release(group, root=ROOT, phase=PHASE):
    path = folder(root, phase) / 'execution_hold.json'
    hold = read(path) if path.is_file() else {}
    require(hold.get('hold') is False and group in hold.get('authorized_groups', [])
            and bool(hold.get('direct_user_authorization')),
            f'{group} is on hold; record the direct user go in {path.relative_to(root)}.')


# ---------------------------------------------------------------- local models

def run_local(cases, case_source, context=None):
    """Exactly the frozen runtimes. Without a context this is the original-setup CLI path,
    which refuses to run unless verify_frozen() passes; chapter4.Study passes a context
    for a labelled reproduction (remapped paths, recorded deviations)."""
    import pandas as pd
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
    os.environ.setdefault('MPLBACKEND', 'Agg')
    if context is None:
        import frozen_source
        ns, _, _ = frozen_source.load(ROOT, stage='prepare')
        protocol = ns['verify_frozen']()
        context = {'ns': ns, 'protocol': protocol, 'profiles': local_profiles(protocol), 'phase': PHASE,
                   'verify': ns['verify_frozen'], 'mode': 'original',
                   'execution': 'Frozen code loaded from chapter4_frozen.py; verify_frozen() passed before and after; '
                                'frozen run_condition(), one first attempt per case, no retries.'}
    ns, protocol, profiles, phase = context['ns'], context['protocol'], context['profiles'], context['phase']
    out = folder(ROOT, phase)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'local.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(ns['RUN_GPT_6_1_SOL'] is False and ns['FALLBACK'] == FALLBACK, 'Unexpected frozen controls.')
        require(ns['PROMPT_MANIFEST']['version'] == protocol['prompts']['version'], 'Prompt version differs.')
        check_cases_against_protocol(cases, protocol)
        import torch
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
                'Exactly one visible CUDA device is required; do not benchmark on CPU.')
        provenance = {'parent_protocol_sha256': sha(ROOT / 'runs/banking77_main_v1/protocol.json')}
        manifest = manifest_for('local', protocol, provenance, cases, case_source, profiles, {
            'mode': context['mode'], 'execution': context['execution'],
            'cuda_device': torch.cuda.get_device_name(0), 'client': client()})
        verify_or_save_manifest(out / 'local' / 'manifest.json', manifest)
        frame = pd.DataFrame(cases)
        for model_id in dict.fromkeys(p['model_id'] for p in profiles):
            group = [p for p in profiles if p['model_id'] == model_id]
            pending = [p for p in group if {r['sample_id'] for r in read_jsonl(
                out / 'local' / p['key'].replace(':', '__') / 'responses.jsonl')} != set(frame.sample_id)]
            if not pending:
                continue
            runtime = ns['make_runtime'](pending[0], phase)
            try:
                runtime.start()
                for entry in pending:
                    ns['run_condition'](runtime, entry, frame, phase, 'local')
            finally:
                runtime.close()
        context['verify']()
    print('Local group complete:', len(profiles), 'configurations x', len(cases), 'cases.')


# ------------------------------------------------------------------ API models

def api_setup(group, cases, case_source, root=ROOT, synthetic=True):
    """Reuse a completed Terra extension's adapter; its reviewed pilot covers this exact request form."""
    module_name, parent_id = API_GROUPS[group]
    m = importlib.import_module(f'scripts.{module_name}')
    protocol, notebook, _, provenance = m.load_study(root)
    if synthetic:
        check_cases_against_protocol(cases, protocol)
    prices = m.read(root / 'config/terra_api_prices.json')
    parent_folder = root / 'runs/api_extension' / parent_id
    parent_manifest = read(parent_folder / 'manifest.json')
    require(sha(parent_folder / 'manifest.json') == read(parent_folder / 'manifest_hash.json')['sha256'],
            f'{parent_id} manifest checksum mismatch.')
    entries = m.entries(protocol)
    require([e['settings'] for e in entries] == [e['settings'] for e in parent_manifest['api_profiles']],
            f'API settings differ from the completed {parent_id} run.')
    review = read(parent_folder / 'technical_review.json')
    require(review.get('manifest_sha256') == sha(parent_folder / 'manifest.json'), f'{parent_id} review is stale.')
    for entry in entries:
        item = review['profiles'].get(entry['key'], {})
        require(set(item.get('checks', {})) == set(CHECKS) and all(v is True for v in item['checks'].values()),
                f'{parent_id} pilot review incomplete: {entry["key"]}')
    frozen_prices = {k: v for k, v in prices.items() if k != 'verified_for_account'}
    ns = m.namespace(protocol, notebook, root / 'runs', prices, {'scope': 'API client only'})
    manifest = manifest_for(group, protocol, provenance, cases, case_source, entries, {
        'model': m.MODEL, 'reasoning_effort': m.REASONING_EFFORT, 'prices': frozen_prices,
        'parent_extension': {'id': parent_id, 'manifest_sha256': sha(parent_folder / 'manifest.json'),
                             'technical_review_sha256': sha(parent_folder / 'technical_review.json')},
        'execution': f'Frozen API transport with the {parent_id} model/effort adapter; original prompts, validator, '
                     'deadlines and first-attempt journal; no retries; stop before the next submission after an '
                     'HTTP/connection error. No new pilot: the request form is identical to the reviewed parent pilot.',
        'client': client()})
    return m, ns, manifest, prices


def api_execute(m, ns, manifest, cases, out, phase, run_id):
    """Frozen API transport, one first attempt per case, halting after a transport error."""
    import pandas as pd
    import requests
    require(bool(os.environ.get('OPENAI_API_KEY')), 'Add OPENAI_API_KEY to .env first.')
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_or_save_manifest(out / 'manifest.json', manifest)
        access = requests.get(f'https://api.openai.com/v1/models/{m.MODEL}',
                              headers={'Authorization': 'Bearer ' + os.environ['OPENAI_API_KEY']}, timeout=30)
        require(access.status_code == 200, f'Access check failed (HTTP {access.status_code}); nothing submitted.')
        save_json(out / 'access_check.json', {'at': now(), 'model': access.json()})
        ns['append_jsonl'](out / 'billing_verification.jsonl', {
            'at': now(), 'verified_for_account': True, 'prices': manifest['prices'],
            'manifest_sha256': sha(out / 'manifest.json')})

        class GuardedAPI(ns['APIRuntime']):
            stopping_error = None

            def prepare(self, messages, condition):
                require(self.stopping_error is None, f'Paused after a transport error: {self.stopping_error}')
                return super().prepare(messages, condition)

            def submit(self, prepared):
                try:
                    return super().submit(prepared)
                except requests.Timeout:
                    raise
                except requests.RequestException as error:
                    self.stopping_error = type(error).__name__
                    raise

        runtime = GuardedAPI(manifest['profiles'][0]['settings'], phase)
        runtime.start()
        try:
            for entry in manifest['profiles']:
                print(f'{run_id}: {entry["key"]} ({len(cases)} cases, resume enabled)', flush=True)
                ns['run_condition'](runtime, entry, pd.DataFrame(cases), phase, run_id)
                require(runtime.stopping_error is None, 'Stopped after a transport error; inspect saved records.')
        finally:
            runtime.close()


def run_api(group, cases, case_source, phase=PHASE):
    from dotenv import load_dotenv
    require_release(group, ROOT, phase)
    load_dotenv(ROOT / '.env')
    m, ns, manifest, prices = api_setup(group, cases, case_source)
    require(prices.get('verified_for_account') is True, 'Verify account billing rates first.')
    api_execute(m, ns, manifest, cases, folder(ROOT, phase) / group, phase, group)
    print(f'{group} complete.')


def request_cost(usage, rates):
    details = usage.get('input_tokens_details') or {}
    cached, written = int(details.get('cached_tokens', 0)), int(details.get('cache_write_tokens', 0))
    ordinary = int(usage['input_tokens']) - cached - written
    return (ordinary * rates['input_per_million'] + cached * rates['cache_read_per_million']
            + written * rates['cache_write_per_million'] + int(usage['output_tokens']) * rates['output_per_million']) / 1e6


def estimate_cost(group, n, prices, root=ROOT):
    _, parent_id = API_GROUPS[group]
    total = 0.0
    for path in (root / 'runs/api_extension' / parent_id / 'test' / parent_id).glob('api__*/responses.jsonl'):
        costs = [request_cost(r['usage'], prices) for r in read_jsonl(path) if isinstance(r.get('usage'), dict)]
        total += sum(costs) / len(costs) * n if costs else 0.0
    return total


# -------------------------------------------------------------------- analysis

def exact_interval(k, n):
    from scipy.stats import beta
    if n == 0:
        return [None, None]
    return [float(beta.ppf(.025, k, n - k + 1)) if k else 0.0, float(beta.ppf(.975, k + 1, n - k)) if k < n else 1.0]


def summarise(rows, cases_by_id=None):
    n = len(rows)
    valid = sum(bool(r['valid_response']) for r in rows)
    rejected = sum(bool(r['rejected']) for r in rows)
    out = {'n': n, 'valid': valid, 'rejected': rejected,
           'oos_recall': rejected / n if n else None, 'oos_recall_ci': exact_interval(rejected, n),
           'invalid': n - valid, 'assigned_supported_intent': valid - rejected}
    if cases_by_id is not None:
        named = [r for r in rows if cases_by_id[r['sample_id']]['nearest_intent'] != 'not_applicable']
        out['n_with_nearest_intent'] = len(named)
        out['predicted_nearest_intent'] = sum(r.get('parsed_intent') == cases_by_id[r['sample_id']]['nearest_intent']
                                              for r in named)
    return out


def analyse(root=ROOT, phase=PHASE, out=None):
    import pandas as pd
    cases, _ = load_cases(root)
    by_id = {c['sample_id']: c for c in cases}
    protocol = read(root / 'runs/banking77_main_v1/protocol.json')
    frozen_banking = {c['sample_id'] for c in protocol['cases'] if c['scope'] == 'oos' and c['domain'] == 'banking'}
    frozen_dirs = {'local': root / 'runs/test/banking77_main_v1',
                   **{g: root / 'runs/api_extension' / pid / 'test' / pid for g, (_, pid) in API_GROUPS.items()}}
    table, failures, assigned = [], [], []
    for group in GROUPS:
        manifest_path = folder(root, phase) / group / 'manifest.json'
        if not manifest_path.exists():
            continue
        for profile in read(manifest_path)['profiles']:
            name = profile['key'].replace(':', '__')
            rows = read_jsonl(folder(root, phase) / group / name / 'responses.jsonl')
            if {r['sample_id'] for r in rows} != set(by_id):
                print(f'Skipping incomplete {group}/{profile["key"]}: {len(rows)}/{len(by_id)}')
                continue
            label = profile['key'] if group == 'local' else profile['key'].replace('api', group)
            s = summarise(rows, by_id)
            frozen = [r for r in read_jsonl(frozen_dirs[group] / name / 'responses.jsonl') if r['sample_id'] in frozen_banking]
            f = summarise(frozen) if len(frozen) == len(frozen_banking) else {}
            table.append({'profile': label, 'group': group, 'n': s['n'], 'rejected': s['rejected'],
                          'oos_recall': s['oos_recall'], 'ci_low': s['oos_recall_ci'][0], 'ci_high': s['oos_recall_ci'][1],
                          'invalid': s['invalid'], 'assigned_supported_intent': s['assigned_supported_intent'],
                          'predicted_nearest_intent': s['predicted_nearest_intent'],
                          'n_with_nearest_intent': s['n_with_nearest_intent'],
                          'frozen_banking_oos_n': f.get('n'), 'frozen_banking_oos_recall': f.get('oos_recall'),
                          'frozen_ci_low': (f.get('oos_recall_ci') or [None])[0],
                          'frozen_ci_high': (f.get('oos_recall_ci') or [None, None])[1]})
            for r in rows:
                if r['failure_category']:
                    failures.append({'profile': label, 'sample_id': r['sample_id'], 'failure_category': r['failure_category']})
                elif not r['rejected']:
                    assigned.append({'profile': label, 'sample_id': r['sample_id'], 'text': r['text'],
                                     'predicted_intent': r['parsed_intent'],
                                     'proposed_nearest_intent': by_id[r['sample_id']]['nearest_intent']})
    out = Path(out) if out else root / 'results/chapter4/synthetic_banking_oos_v4'
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(table).to_csv(out / 'oos_rejection.csv', index=False)
    pd.DataFrame(failures, columns=['profile', 'sample_id', 'failure_category']).to_csv(out / 'invalid_responses.csv', index=False)
    pd.DataFrame(assigned, columns=['profile', 'sample_id', 'text', 'predicted_intent', 'proposed_nearest_intent']
                 ).to_csv(out / 'supported_assignments.csv', index=False)
    save_json(out / 'analysis_provenance.json', {
        'at': now(), 'extension_id': EXT_ID, 'runner_sha256': sha(Path(__file__)), 'profiles': len(table),
        'manifests': {g: sha(folder(root, phase) / g / 'manifest.json') for g in GROUPS
                      if (folder(root, phase) / g / 'manifest.json').exists()},
        'definition': 'oos_recall = valid None_of_the_above answers / all 98 cases, invalid responses counted as '
                      'failures; 95% exact Clopper-Pearson intervals as in the frozen analysis. The frozen banking-OOS '
                      'columns use the same profile on the 24 frozen test cases; the two sets are not pooled.'})
    print(f'Wrote {len(table)} profiles to {out.relative_to(root)}')
    return pd.DataFrame(table)


# ------------------------------------------------------------------------ main

def check(root=ROOT):
    cases, source = load_cases(root)
    protocol, _, provenance = parent(root)
    check_cases_against_protocol(cases, protocol)
    print('Frozen protocol verified:', provenance['parent_protocol_sha256'])
    print(f'Cases: {len(cases)} approved; excluded: {[e["sample_id"] for e in source["excluded"]]}')
    profiles = local_profiles(protocol)
    print(f'local: {len(profiles)} configurations, {len(profiles) * len(cases)} requests '
          '(full frozen verification runs only on the GPU server)')
    for group in API_GROUPS:
        m, ns, manifest, prices = api_setup(group, cases, source, root)
        runtime = ns['APIRuntime'](manifest['profiles'][0]['settings'], PHASE)
        for entry in manifest['profiles']:
            for case in cases:
                body = runtime.prepare(ns['messages_for'](case['text'], entry['condition']), entry['condition'])['body']
                require(body['model'] == m.MODEL and body['reasoning']['effort'] == m.REASONING_EFFORT,
                        f'{group} request differs from its adapter.')
        print(f'{group}: {len(manifest["profiles"])} conditions, {len(manifest["profiles"]) * len(cases)} requests, '
              f'estimated USD {estimate_cost(group, len(cases), prices, root):.2f} before tax '
              '(from mean cost per request in the parent test run)')
    hold = folder(root) / 'execution_hold.json'
    print('API release:', read(hold) if hold.exists() else 'none recorded (API stages refuse to run)')
    print('Offline check passed. No model calls and no files written.')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', nargs='?', default='check', choices=('check', *GROUPS, 'analyse'))
    args = parser.parse_args()
    if args.stage == 'check':
        return check()
    if args.stage == 'analyse':
        return analyse()
    cases, source = load_cases()
    if args.stage == 'local':
        return run_local(cases, source)
    return run_api(args.stage, cases, source)


if __name__ == '__main__':
    try:
        main()
    except RuntimeError as error:
        sys.exit(str(error))
