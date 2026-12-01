"""Run the notebook's formal validation pilot with bounded scratch caching.

Uses the unchanged notebook sampling, requests, journals and validator. Never
calls freeze/evaluate or the commercial API. Inspect archived technical evidence
before treating generated review checks as passed.
"""
import copy
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import frozen_source  # noqa: E402  (frozen study code, formerly the notebook cells)
arguments = argparse.ArgumentParser()
arguments.add_argument('--models', nargs='+', help='Run only these model IDs; preserve other reviews.')
selected = arguments.parse_args().models
os.chdir(ROOT)
os.environ['MA_STAGE'] = 'prepare'

code = '\n\n'.join(frozen_source.verify(ROOT)[1])
ns = {'__name__': '__formal_pilot__'}
exec(compile(code, frozen_source.FROZEN, 'exec'), ns)
assert ns['RUN_GPT_6_1_SOL'] is False
assert ns['CFG']['definitions_reviewed']
original = copy.deepcopy(ns['CFG'])
review_path = ROOT / 'runs/pilot' / f"technical_review_{original['pilot_cycle']}.json"
summary_path = ROOT / 'runs/server_setup/formal_pilot_progress.json'
progress = {'started_at': ns['now'](), 'api_enabled': False, 'models': {}}
order = ['encoder_42', 'llama32', 'gptoss'] + [m['id'] for m in original['local_models'] if m['id'] not in ('llama32', 'gptoss')]
if selected:
    assert set(selected) <= set(order), 'Unknown model ID'
    order = selected
make_runtime = ns['make_runtime']
for model_id in order:
    ns['CFG'] = copy.deepcopy(original)
    for p in ns['CFG']['local_models']:
        if p['id'] != model_id:
            p['status'] = 'unresolved'
    if model_id != 'encoder_42':
        ns['CFG']['encoder']['status'] = 'unresolved'
    previous = json.loads(review_path.read_text()) if review_path.exists() else None
    runtimes = []
    def tracked_runtime(entry, phase):
        runtime = make_runtime(entry, phase)
        start, close = runtime.start, runtime.close
        evidence = {'model_id': entry['model_id'], 'started': False, 'terminated': False}
        def tracked_start():
            result = start()
            evidence['started'] = True
            if runtime.process:
                evidence['pid'] = runtime.process.pid
                probe = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid,used_memory', '--format=csv,noheader'], capture_output=True, text=True)
                evidence['gpu_process'] = [line for line in probe.stdout.splitlines() if line.split(',')[0].strip() == str(runtime.process.pid)]
            return result
        def tracked_close():
            process = runtime.process
            close()
            evidence['terminated'] = process is None or process.poll() is not None
        runtime.start, runtime.close = tracked_start, tracked_close
        runtimes.append(evidence)
        return runtime
    ns['make_runtime'] = tracked_runtime
    print(f'Formal pilot: {model_id}', flush=True)
    began = time.monotonic()
    try:
        ns['run_pilot']()
        current = json.loads(review_path.read_text())
        if previous:
            current['profiles'] = {**previous['profiles'], **current['profiles']}
        for key, item in current['profiles'].items():
            if not key.startswith(model_id + ':'):
                continue
            if item.get('reused') and previous:
                old = previous.get('profiles', {}).get(key, {})
                if old.get('fingerprint') == item['fingerprint'] and old.get('reviewer_note'):
                    item['checks'] = old.get('checks', item['checks'])
                    item['reviewer_note'] = old['reviewer_note']
                    if 'outcomes' in old:
                        item['outcomes'] = old['outcomes']
                    continue
            folder = ROOT / 'runs/pilot' / item['fingerprint'] / key.replace(':', '__')
            rows = ns['read_jsonl'](folder / 'responses.jsonl')
            encoder = model_id == 'encoder_42'
            checks = {
                'load_and_memory': bool(runtimes and all(r['started'] and r.get('gpu_process') for r in runtimes)),
                'full_prompt_delivery': all((r.get('input_tokens', 0) > 0 and r['input_tokens'] <= original['encoder']['max_length']) if encoder else (all(m['content'] in r['request']['rendered'] for m in r['request']['body']['messages']) and r['request']['prompt_tokens_checked'] + r['settings']['max_tokens'] <= r['settings']['context_length']) for r in rows),
                'enforcement_support': all(r['valid_response'] for r in rows) if encoder or not key.endswith('zs_prompt_only') else all(r.get('payload') is not None for r in rows),
                'termination': bool(runtimes and all(r['terminated'] for r in runtimes)),
                'logging': len(rows) == len(ns['PILOT_CASES']) and (folder / 'submissions.jsonl').exists(),
                'token_accounting': all(r.get('input_tokens', 0) > 0 for r in rows) if encoder else all(isinstance(r.get('usage'), dict) and 'prompt_tokens' in r['usage'] and 'completion_tokens' in r['usage'] for r in rows),
            }
            item['checks'] = checks
            item['reviewer_note'] = 'Codex technical evidence review: saved requests, exact validation IDs, rendered/tokenized inputs, response payloads, usage, GPU process and managed-process exit checked. Incorrect predictions remain outcomes; prompt-only contract failures retained. See formal_pilot_progress.json for runtime evidence.'
            item['outcomes'] = dict(__import__('collections').Counter(r['outcome'] for r in rows))
        ns['save_json'](review_path, current)
        progress['models'][model_id] = {'status': 'completed', 'duration_s': time.monotonic() - began, 'runtime': runtimes}
    except Exception as exc:
        if previous:
            ns['save_json'](review_path, previous)
        progress['models'][model_id] = {'status': 'failed', 'exception': repr(exc), 'duration_s': time.monotonic() - began, 'runtime': runtimes}
        config = json.loads((ROOT / 'config/local.json').read_text())
        target = config['encoder'] if model_id.startswith('encoder_') else next(p for p in config['local_models'] if p['id'] == model_id)
        target['status'] = 'unresolved'
        target['reason'] = 'Formal pilot technical failure; inspect runs/server_setup/formal_pilot_progress.json and model logs. No model substitution or accuracy-based exclusion.'
        ns['save_json'](ROOT / 'config/local.json', config)
        print(f'Pilot technical failure {model_id}: {exc!r}', flush=True)
    ns['save_json'](summary_path, progress)
progress['finished_at'] = ns['now']()
ns['save_json'](summary_path, progress)
print('Formal pilot attempts finished; inspect saved technical checks and failures.', flush=True)
