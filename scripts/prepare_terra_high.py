"""Freeze and verify the held high extension offline; never authorize or infer."""
import json
import subprocess
from pathlib import Path
from unittest.mock import patch

try:
    from scripts import run_terra_api as low
    from scripts import run_terra_high_api as high
except ModuleNotFoundError:
    import run_terra_api as low
    import run_terra_high_api as high


def prepare(verify_only=False):
    """Prepare the held extension, or with verify_only re-check a prepared one without writing."""
    root = high.ROOT
    folder = root / 'runs/api_extension/banking77_main_v1_terra_high_v1'
    if not verify_only:
        high.require(high.read(folder / 'execution_hold.json')['hold'] is True,
                     'This preparation command only operates while execution remains held. '
                     'Use --verify to re-check the prepared extension.')
        high.require(not any(folder.glob('*/**/submissions.jsonl')),
                     'Already submitted; preserve this prepared snapshot.')
    protocol, notebook, pilot, provenance = high.load_study()
    if verify_only:
        provenance = high.frozen_source.as_saved(provenance, high.read(folder / 'manifest.json')['provenance'])
    prices = high.read(root / 'config/terra_api_prices.json')
    manifest = high.manifest_for(protocol, pilot, provenance, prices, folder.name)
    ns = high.namespace(protocol, notebook, folder, prices, manifest['client'])
    low_ns = low.namespace(protocol, notebook, folder, prices, manifest['client'])
    before = low_ns['APIRuntime'](low.entries(protocol)[0]['settings'], 'test')
    after = ns['APIRuntime'](high.entries(protocol)[0]['settings'], 'test')
    verified = 0
    # Hard fail even on an accidental network call during offline preparation.
    with patch.object(high.requests.sessions.Session, 'request',
                      side_effect=RuntimeError('Network forbidden during preparation')):
        for condition in high.CONDITIONS:
            for case in pilot + protocol['cases']:
                messages = ns['messages_for'](case['text'], condition)
                expected = before.prepare(messages, condition)
                expected['body']['reasoning']['effort'] = 'high'
                high.require(after.prepare(messages, condition) == expected,
                             'A request field other than reasoning effort differs.')
                verified += 1
    if verify_only:
        high.require(high.sha(folder / 'manifest.json') == high.read(folder / 'manifest_hash.json')['sha256'],
                     'Extension manifest checksum mismatch.')
        saved = high.read(folder / 'manifest.json')
        high.require(high.frozen_source.runner_matches(Path(high.__file__), folder / 'archive/run_terra_high_api.py',
                                                       saved['runner_sha256']), 'Terra runner changed.')
        # As in the audit: the runner is checked above, and the machine that prepared the run
        # stays recorded instead of having to match the one re-checking it.
        manifest.update(runner_sha256=saved['runner_sha256'], client=saved['client'], environment=saved['environment'])
        high.require(saved == manifest, 'The saved high manifest differs from a fresh preparation.')
        print(json.dumps({'prepared_extension_verified': True, 'files_written': 0,
                          'requests_differing_from_low_only_in_effort': verified}, indent=2))
        return
    high.verify_or_save_manifest(ns, folder / 'manifest.json', manifest)
    archive = folder / 'archive'
    source_names = ['scripts/run_terra_high_api.py', 'scripts/review_terra_high_pilot.py',
                    'scripts/audit_terra_high_evaluation.py', 'scripts/supervise_terra_high_evaluation.py',
                    'scripts/prepare_terra_high.py', 'scripts/diagnose_terra_low.py',
                    'config/terra_high_api_amendment.json', 'config/terra_api_prices.json']
    for name in source_names:
        target = archive / Path(name).name
        content = (root / name).read_bytes()
        if target.exists():
            high.require(target.read_bytes() == content, 'Prepared source snapshot changed: ' + name)
        else:
            target.write_bytes(content)
    protected_paths = ['empirical_chapter4.ipynb', 'config', 'runs/banking77_main_v1',
                       'runs/api_extension/banking77_main_v1_terra_low_v1',
                       'runs/api_extension/banking77_main_v1_sol_v1', 'results/chapter4',
                       'results/archive/chapter4_local_only_banking77_main_v1',
                       'scripts/run_terra_api.py', 'scripts/audit_terra_evaluation.py',
                       'scripts/review_terra_pilot.py', 'scripts/supervise_terra_evaluation.py',
                       'scripts/export_chapter4_with_terra.py']
    baseline = subprocess.check_output(['git', 'ls-files', '-z', '--', *protected_paths], cwd=root).decode().split('\0')
    baseline = [name for name in baseline if name and name != 'config/terra_high_api_amendment.json'
                and not name.startswith('results/chapter4/terra_low_diagnosis/')]
    protected = {name: high.sha(root / name) for name in baseline if (root / name).is_file()}
    report = {'prepared_at': ns['now'](), 'state': 'held_pending_direct_user_go',
              'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
              'inference_requests_sent': 0, 'network_calls_sent': 0,
              'high_pilot_attempts_recorded': 0, 'high_test_attempts_recorded': 0,
              'prospective_pilot_requests': len(pilot) * 3,
              'prospective_test_requests': len(protocol['cases']) * 3,
              'all_prospective_requests_differ_from_low_only_in_effort': verified,
              'manifest_sha256': high.sha(folder / 'manifest.json'),
              'diagnosis_sha256_at_preparation': high.sha(root / 'results/chapter4/terra_low_diagnosis/diagnosis.json'),
              'source_sha256': {name: high.sha(root / name) for name in source_names},
              'protected_original_files': protected,
              'execution_hold_sha256': high.sha(folder / 'execution_hold.json')}
    ns['save_json'](folder / 'setup_verification.json', report)
    ns['save_json'](folder / 'prepared_artifact_checksums.json', {
        'captured_at': ns['now'](), 'phase': 'held preparation; not pilot/test completion',
        'files': {str(p.relative_to(folder)): high.sha(p) for p in sorted(folder.rglob('*'))
                  if p.is_file() and p.name != 'prepared_artifact_checksums.json'}})
    print(json.dumps({k: v for k, v in report.items() if k not in
                      ('protected_original_files', 'source_sha256')}, indent=2))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true',
                        help='Re-check the prepared extension and all prospective requests; write nothing.')
    prepare(verify_only=parser.parse_args().verify)
