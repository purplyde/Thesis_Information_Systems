"""Check protocol-freeze prerequisites without freezing or running inference."""
import json
import sys
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import frozen_source  # noqa: E402  (frozen study code, formerly the notebook cells)
# load() runs the frozen cells with the guard that restores frozen inputs they rewrite.
ns = frozen_source.load(ROOT, 'prepare')[0]
assert ns['RUN_GPT_6_1_SOL'] is False
config = ns['CFG']
frozen_source.require(Path(config['llama_server']).is_file(),
                      'The readiness audit re-checks the pilot fingerprints, which include the original server '
                      'paths and its llama-server build, so it only runs on the original server setup (missing: '
                      + config['llama_server'] + '). Elsewhere the notebook runs as a labelled reproduction.')
review = ns['load_json'](ROOT / 'runs/pilot' / f"technical_review_{config['pilot_cycle']}.json")
entries = ns['profiles']()
fingerprints = {}
for entry in entries:
    if entry['status'] == 'executable' and ns['execution_enabled'](entry):
        ns['require_pilot_review'](entry, review, entries)
        key = 'encoder_42:encoder' if entry['condition'] == 'encoder' else entry['key']
        fingerprints[key] = review['profiles'][key]['fingerprint']
assert len(fingerprints) == 28
for key, fingerprint in fingerprints.items():
    folder = ROOT / 'runs/pilot' / fingerprint / key.replace(':', '__')
    rows = ns['read_jsonl'](folder / 'responses.jsonl')
    assert len(rows) == 20 and {r['sample_id'] for r in rows} == set(review['cases']['ids'])
    assert all(r['partition'] == 'validation' for r in rows)
    if not key.startswith('encoder'):
        assert all(all(m['content'] in r['request']['rendered'] for m in r['request']['body']['messages']) for r in rows)
assert config['definitions_reviewed'] and config['definition_review_note']
annotation_hash = ns['sha_file'](ROOT / 'data/annotation/final_annotations.csv')
for seed in [13, 42, 2026]:
    assert ns['load_json'](ROOT / f'models/encoder/seed_{seed}/threshold.json')['annotation_hash'] == annotation_hash
scope = config['shared_resource_scope']
assert scope['verified'] and scope['gpu_authorized'] and scope['cpu_threads'] == config['hardware']['cpu_threads']
assert ns['sha_file'](ROOT / scope['evidence_artifact']) == scope['evidence_sha256']
for p in config['local_models']:
    if p.get('backend_binary_sha256'):
        assert ns['sha_file'](p['llama_server']) == p['backend_binary_sha256']
    assert p['timeout_s'] >= max(s['deadline_s'] for s in config['scenarios'])
cache = Path(config['artifact_cache']['root']).expanduser()
# The scratch cache only exists while models are downloaded; measure the disk it would be created on.
disk = shutil.disk_usage(next(p for p in (cache, *cache.parents) if p.exists()))
owned = sum(path.stat().st_size for p in config['local_models'] for filename in p['artifact']['files']
            for path in [cache / p['id'] / filename] if path.exists())
largest = max(sum(sizes.values()) for sizes in config['artifact_cache']['file_sizes'].values())
assert largest + config['artifact_cache']['free_margin_bytes'] <= disk.free + owned
# Hashes include persistent manifests, checkpoint weights, templates and patches.
# No ephemeral GGUF must be downloaded merely to audit or freeze the protocol.
hashes = ns['protocol_inputs']()
assert not any(key.endswith('.gguf') for key in hashes)
assert config['scenario_review']['reviewed'] and not config['scenario_review']['numerical_values_changed']
assert len(ns['OOS_TEST']) == 987 and int((ns['OOS_TEST'].domain == 'banking').sum()) == 24
result = {'ready_for_authorized_local_protocol_freeze': True,
          'matched_pilot_profiles': fingerprints, 'persistent_protocol_hashes': hashes,
          'resource_scope': 'Verified shared interactive access; no exclusive reservation',
          'cache_largest_model_bytes': largest, 'cache_capacity_available_after_owned_eviction_bytes': disk.free + owned,
          'banking_oos_test_n': 24, 'banking_evidence_sparse': True,
          'scenarios_reviewed_without_tuning': True, 'api_enabled': False,
          'api_configuration': config['api']['status'], 'freeze_performed': False, 'test_evaluation_performed': False,
          'limits': ['Shared workload affects resource/timing measurements',
                    'Inherited Conda dependency issues remain documented',
                    'Scratch capacity/network/model availability must be rechecked when execution resumes',
                    'Commercial reference unresolved and disabled; no API benchmark result']}
saved_path = ROOT / 'runs/server_setup/readiness_audit.json'
if not saved_path.exists():
    ns['save_json'](saved_path, result)
    print('Readiness audit passed: 28 pilot fingerprints match; cache plan, resources, dependencies, corrections and scenarios documented. No freeze or evaluation performed.')
else:
    # A re-run after the freeze keeps the original pre-freeze record and compares against it.
    saved = ns['load_json'](saved_path)
    assert saved['matched_pilot_profiles'] == fingerprints, 'Pilot fingerprints differ from the saved readiness audit.'
    before, now = saved['persistent_protocol_hashes'], hashes
    print(json.dumps({'readiness_audit_rerun_passed': True, 'saved_record_kept_unchanged': str(saved_path.relative_to(ROOT)),
                      'matched_pilot_profiles': len(fingerprints),
                      'note': 'The saved record predates the protocol freeze; the frozen protocol, which the code '
                              'was verified against above, is the reference. Differences show pre-freeze edits.',
                      'persistent_hashes_differing_from_saved': sorted(k for k in before.keys() | now.keys() if before.get(k) != now.get(k)),
                      'cache_capacity_available_after_owned_eviction_bytes': disk.free + owned,
                      'cache_largest_model_bytes': largest}, indent=2))
