"""Run the held Terra-high exploratory extension; preserve every prior run.

Only allowlisted definitions are loaded from the frozen notebook. No preparation,
training, local runtime, original freeze verifier, or original analysis is run.
The API adapter changes only the selected model and explicit reasoning effort.
"""
import argparse
import ast
import copy
import fcntl
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import jsonschema
import pandas as pd
import psutil
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import frozen_source  # noqa: E402
MODEL = 'gpt-6.1-terra'
REASONING_EFFORT = 'high'
CONDITIONS = ('zs_enforced', 'five_enforced', 'zs_prompt_only')
DEFINITIONS = {
    'now', 'sha_file', 'canonical', 'digest', 'save_json', 'load_json',
    'append_jsonl', 'read_jsonl', 'messages_for', 'DuplicateKey', 'unique_object',
    'validate_payload', 'score_record', 'resource_monitor', 'RequestDeadline',
    'deadline', 'APIRuntime', 'execution_enabled', 'run_condition',
}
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


def code_hash(notebook):
    sources = [re.sub(r'^(STAGE|RUN_GPT_6_1_SOL) = .*$',
                      lambda m: m.group(1) + ' = <execution control>',
                      ''.join(c['source']), flags=re.MULTILINE)
               for c in notebook['cells'] if c['cell_type'] == 'code']
    canonical = json.dumps(sources, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def load_study(root=ROOT):
    """Read verified parent inputs; do not require Linux binaries or weights."""
    parent = root / 'runs/banking77_main_v1/protocol.json'
    protocol = read(parent)
    require(sha(parent) == read(parent.with_name('protocol_hash.json'))['sha256'],
            'Parent protocol checksum mismatch.')
    archived = parent.parent / 'archive/empirical_chapter4.ipynb'
    notebook = read(archived)
    require(code_hash(notebook) == protocol['hashes']['empirical_chapter4.ipynb:code'],
            f'Frozen notebook code differs: {archived}')
    # The study code now runs from chapter4_frozen.py; confirm it is the same frozen code.
    frozen_source.verify(root)
    verified, omitted = {}, {}
    for name, expected in protocol['hashes'].items():
        if name.endswith(':code'):
            continue
        path = root / name
        if not path.is_file() and name.startswith('models/encoder/'):
            omitted[name] = 'Local encoder artifact is not used by this API supplement.'
            continue
        require(path.is_file() and sha(path) == expected, f'Parent input mismatch: {name}')
        verified[name] = expected
    require(protocol['prompts'] == read(root / 'data/manifests/prompts.json'),
            'Saved prompts differ from the frozen protocol.')
    require([c['sample_id'] for c in protocol['cases']] == protocol['case_order'],
            'Frozen test order mismatch.')
    require(len(set(protocol['case_order'])) == len(protocol['case_order']), 'Duplicate test IDs.')
    # Reuse the exact validation cases recorded by an originally reviewed pilot.
    key = 'llama32:zs_enforced'
    fingerprint = protocol['pilot']['profiles'][key]['fingerprint']
    pilot_path = root / 'runs/pilot' / fingerprint / 'llama32__zs_enforced/responses.jsonl'
    pilot_rows = [json.loads(line) for line in pilot_path.read_text().splitlines() if line.strip()]
    require([r['sample_id'] for r in pilot_rows] == protocol['pilot']['cases']['ids'],
            'Original pilot IDs/order mismatch.')
    require(all(r['partition'] == 'validation' and
                r['prompt_version'] == protocol['prompts']['version'] for r in pilot_rows),
            'Original pilot partition/prompt mismatch.')
    require(not set(protocol['case_order']) & {r['sample_id'] for r in pilot_rows},
            'Pilot/test overlap.')
    fields = ('sample_id', 'text', 'partition', 'scope', 'domain', 'reference')
    pilot_cases = [{k: row[k] for k in fields} for row in pilot_rows]
    provenance = {'parent_protocol_sha256': sha(parent),
                  'archived_notebook_sha256': sha(archived),
                  'verified_parent_inputs': verified, 'unused_missing_encoder_inputs': omitted,
                  'pilot_source': str(pilot_path.relative_to(root)),
                  'pilot_source_sha256': sha(pilot_path)}
    return protocol, notebook, pilot_cases, provenance


def namespace(protocol, notebook, folder, prices, client):
    ns = dict(globals())
    found = set()
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        for node in ast.parse(''.join(cell['source'])).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in DEFINITIONS:
                require(node.name not in found, f'Duplicate definition: {node.name}')
                exec(compile(ast.Module(body=[node], type_ignores=[]),
                             '<frozen-notebook-definitions>', 'exec'), ns)
                found.add(node.name)
    require(found == DEFINITIONS, f'Missing frozen definitions: {DEFINITIONS - found}')
    prompt = protocol['prompts']
    cfg = copy.deepcopy(protocol['config'])
    cfg['api'] = copy.deepcopy(entries(protocol)[0]['settings'])
    cfg['hardware'] = client
    cfg['prices'] = prices
    frozen_api = ns['APIRuntime']

    class TerraRuntime(frozen_api):
        def prepare(self, messages, condition):
            prepared = super().prepare(messages, condition)
            prepared['body']['model'] = self.profile['model']
            prepared['body']['reasoning']['effort'] = self.profile['reasoning_effort']
            return prepared

    ns['FrozenAPIRuntime'] = frozen_api
    ns['APIRuntime'] = TerraRuntime
    ns.update(CFG=cfg, RUNS=folder, PROMPT_MANIFEST=prompt, PROMPT_BASE=prompt['base'],
              demos=prompt['demonstrations'], SCHEMA=prompt['schema'],
              FALLBACK='None_of_the_above', RUN_GPT_6_1_SOL=True)
    return ns


def entries(protocol):
    result = copy.deepcopy([p for p in protocol['profiles'] if p['model_id'] == 'api'])
    require([p['condition'] for p in result] == list(CONDITIONS), 'Unexpected API conditions.')
    for entry in result:
        require(entry['supported'], f'Unsupported condition: {entry["key"]}')
        require(entry['settings']['base_url'] == 'https://api.openai.com/v1',
                'This runner only sends credentials to the official OpenAI endpoint.')
        entry['status'] = 'executable'
        entry['settings']['model'] = MODEL
        entry['settings']['reasoning_effort'] = REASONING_EFFORT
        entry['reason'] = 'Exploratory Terra-high sensitivity extension; all local, Terra-low and Sol artifacts preserved.'
    return result


def manifest_for(protocol, pilot, provenance, prices, extension_id):
    # Billing confirmation is an execution prerequisite, not a price change.
    # Keep the actual rates immutable while allowing confirmation after pilot.
    frozen_prices = {k: v for k, v in prices.items() if k != 'verified_for_account'}
    return {
        'extension_id': extension_id, 'parent_study_id': protocol['study_id'],
        'purpose': 'Exploratory high-versus-low reasoning extension chosen after observing completed test results.',
        'api_amendment': read(ROOT / 'config/terra_high_api_amendment.json'),
        'baseline_low_manifest_sha256': sha(ROOT / 'runs/api_extension/banking77_main_v1_terra_low_v1/manifest.json'),
        'analysis_plan_sha256': sha(ROOT / 'runs/api_extension/banking77_main_v1_terra_high_v1/ANALYSIS_PLAN.md'),
        'provenance': provenance, 'runner_sha256': sha(Path(__file__)),
        'api_profiles': entries(protocol), 'prices': frozen_prices,
        'billing_confirmation': 'Recorded per phase in billing_verification.jsonl; actual rates are frozen here.',
        'pilot_cases': pilot, 'test_cases': protocol['cases'],
        'test_case_order': protocol['case_order'], 'prompt_version': protocol['prompts']['version'],
        'client': {'host': platform.node(), 'platform': platform.platform(),
                   'python': sys.version, 'logical_cpus': psutil.cpu_count(),
                   'ram_total_bytes': psutil.virtual_memory().total,
                   'scope': 'API client only; provider compute and memory are unobserved'},
        'environment': dict(sorted((dist.metadata['Name'], dist.version)
                                   for dist in importlib.metadata.distributions()
                                   if dist.metadata['Name'])),
        'execution': 'Frozen API transport with only model/reasoning selection adapted to Terra high; original prompts, validator, deadlines, sequential conditions and first-attempt journal; no retries. Stop before the next submission after an HTTP/connection error.',
        'limits': ['API access and timing are measured on this client after the local run.',
                   'Original Linux dependency/binary verification is not claimed on macOS.',
                   'The API alias is unpinned; each response retains the returned model.',
                   'API seed metadata is inherited; no seed is sent by the frozen APIRuntime.'],
    }


def verify_or_save_manifest(ns, path, expected):
    if path.exists():
        require(sha(path) == read(path.with_name('manifest_hash.json'))['sha256'],
                'Extension manifest checksum mismatch.')
        require(read(path) == expected,
                'Extension inputs/settings/client changed. Preserve this extension; use a new ID.')
    else:
        require(not any(path.parent.glob('*/**/submissions.jsonl')),
                'Journals exist without an extension manifest; preserve and inspect.')
        archive = path.parent / 'archive'
        archive.mkdir(parents=True, exist_ok=True)
        (archive / 'run_terra_high_api.py').write_bytes(Path(__file__).read_bytes())
        ns['save_json'](path, expected)
        ns['save_json'](path.with_name('manifest_hash.json'), {'sha256': sha(path)})


def verify_review(ns, folder, manifest):
    require((folder / 'technical_review.json').is_file(),
            'Terra-high pilot review missing. Run and review its pilot first; prior reviews cannot be reused.')
    review = read(folder / 'technical_review.json')
    require(review.get('manifest_sha256') == sha(folder / 'manifest.json'), 'Pilot review is stale.')
    for entry in manifest['api_profiles']:
        item = review.get('profiles', {}).get(entry['key'], {})
        require(set(item.get('checks', {})) == set(CHECKS) and
                all(value is True for value in item['checks'].values()) and item.get('reviewer_note'),
                f'Complete the technical pilot review: {entry["key"]}')
        path = folder / 'pilot' / manifest['extension_id'] / entry['key'].replace(':', '__') / 'responses.jsonl'
        rows = ns['read_jsonl'](path)
        require(item.get('responses_sha256') == sha(path), f'Pilot records changed: {entry["key"]}')
        require([r['sample_id'] for r in rows] == [r['sample_id'] for r in manifest['pilot_cases']],
                f'Pilot incomplete: {entry["key"]}')


def require_execution_permission(folder, stage):
    """Both pilot and test require a recorded direct user release before network."""
    path = folder / 'execution_hold.json'
    require(path.is_file(), 'Terra-high execution is on hold; waiting for the user go.')
    hold = read(path)
    require(hold.get('hold') is False and stage in hold.get('authorized_stages', [])
            and bool(hold.get('direct_user_authorization')),
            'Terra-high execution is on hold; waiting for the user go.')


def run(ns, folder, manifest, stage):
    require_execution_permission(folder, stage)
    phase = 'test' if stage == 'evaluate' else 'pilot'
    if stage == 'evaluate':
        require(ns['CFG']['prices'].get('verified_for_account') is True,
                'Verify account billing rates in config/terra_api_prices.json before the final run.')
        verify_review(ns, folder, manifest)
    cases = pd.DataFrame(manifest['test_cases'] if stage == 'evaluate' else manifest['pilot_cases'])
    # Read-only access check before submitting any classification requests.
    require(bool(os.environ.get('OPENAI_API_KEY')), 'Add OPENAI_API_KEY to .env first.')
    access = requests.get('https://api.openai.com/v1/models/gpt-6.1-terra',
                          headers={'Authorization': 'Bearer ' + os.environ['OPENAI_API_KEY']}, timeout=30)
    require(access.status_code == 200, f'Terra access check failed (HTTP {access.status_code}); no classification submitted.')
    ns['save_json'](folder / 'access_check.json', {'at': ns['now'](), 'model': access.json()})
    ns['append_jsonl'](folder / 'billing_verification.jsonl', {
        'at': ns['now'](), 'stage': stage,
        'verified_for_account': ns['CFG']['prices'].get('verified_for_account') is True,
        'prices': manifest['prices'], 'manifest_sha256': sha(folder / 'manifest.json')})
    class GuardedAPI(ns['APIRuntime']):
        # Keep the failed first attempt in the original journal, then halt before
        # another case is submitted. Never retry or alter the scored response.
        stopping_error = None

        def prepare(self, messages, condition):
            require(self.stopping_error is None,
                    f'Paused after a transport error; inspect the saved response: {self.stopping_error}')
            return super().prepare(messages, condition)

        def submit(self, prepared):
            try:
                return super().submit(prepared)
            except requests.Timeout:
                raise
            except requests.RequestException as error:
                self.stopping_error = type(error).__name__
                raise

    runtime = GuardedAPI(manifest['api_profiles'][0]['settings'], phase)
    runtime.start()
    try:
        for entry in manifest['api_profiles']:
            print(f'{phase}: {entry["key"]} ({len(cases)} cases, resume enabled)', flush=True)
            ns['run_condition'](runtime, entry, cases, phase, manifest['extension_id'])
            require(runtime.stopping_error is None, 'Stopped after a transport error; inspect saved records.')
    finally:
        runtime.close()
    if stage == 'pilot':
        path = folder / 'technical_review.json'
        if not path.exists():
            ns['save_json'](path, {'manifest_sha256': sha(folder / 'manifest.json'),
                'profiles': {entry['key']: {
                    'responses_sha256': sha(folder / 'pilot' / manifest['extension_id'] /
                                            entry['key'].replace(':', '__') / 'responses.jsonl'),
                    'checks': dict.fromkeys(CHECKS, False), 'reviewer_note': ''}
                    for entry in manifest['api_profiles']}})
        print(f'Pilot complete. Inspect requests, payloads, usage and termination, then complete {path}.')
    print('Completed stage:', stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', nargs='?', choices=('check', 'pilot', 'evaluate'), default='check')
    parser.add_argument('--extension-id', default='banking77_main_v1_terra_high_v1')
    args = parser.parse_args()
    require(bool(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', args.extension_id)), 'Invalid extension ID.')
    require(args.extension_id == 'banking77_main_v1_terra_high_v1',
            'Use the dedicated Terra-high extension ID; preserve all prior folders.')
    folder = ROOT / 'runs/api_extension' / args.extension_id
    if args.stage != 'check':
        require_execution_permission(folder, args.stage)
    load_dotenv(ROOT / '.env')
    protocol, notebook, pilot, provenance = load_study()
    prices = read(ROOT / 'config/terra_api_prices.json')
    amendment = read(ROOT / 'config/terra_high_api_amendment.json')
    require(amendment['model'] == MODEL and amendment['reasoning_effort'] == REASONING_EFFORT,
            'Amendment must specify gpt-6.1-terra with high reasoning.')
    require(amendment['parent_protocol_sha256'] == provenance['parent_protocol_sha256'],
            'Amendment references a different parent protocol.')
    require(all(type(prices[k]) in (int, float) and prices[k] >= 0 for k in (
        'input_per_million', 'cache_read_per_million', 'cache_write_per_million', 'output_per_million')),
        'Invalid API prices.')
    manifest = manifest_for(protocol, pilot, provenance, prices, args.extension_id)
    folder = ROOT / 'runs/api_extension' / args.extension_id
    ns = namespace(protocol, notebook, folder, prices, manifest['client'])
    print('Parent protocol verified:', provenance['parent_protocol_sha256'])
    print(f'Terra only: {len(pilot) * 3} pilot + {len(protocol["cases"]) * 3} final requests.')
    print('API key configured:', bool(os.environ.get('OPENAI_API_KEY')))
    print('Account prices verified:', prices.get('verified_for_account') is True)
    print('Separate output folder:', folder)
    if args.stage == 'check':
        print('Read-only check passed. No model calls or original-file writes.')
        return
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'runner.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another Terra runner is active.') from None
        require(bool(os.environ.get('OPENAI_API_KEY')), 'Add OPENAI_API_KEY to .env first.')
        verify_or_save_manifest(ns, folder / 'manifest.json', manifest)
        run(ns, folder, manifest, args.stage)
        # Recheck parent inputs after execution without invoking local runtimes.
        require(load_study()[3] == provenance, 'Parent inputs changed during execution.')


if __name__ == '__main__':
    try:
        main()
    except RuntimeError as error:
        sys.exit(str(error))
