"""Upload original encoder checkpoints and verify each by streamed download.

Uses the existing environment's requests package and current GitHub credential.
No token is printed, persisted, or placed in release metadata.
"""
import hashlib
import json
from pathlib import Path
import subprocess

import requests

from restore_encoder_weights import ROOT, github_token, sha_file


def main():
    manifest = json.loads((ROOT / 'snapshot/encoder_weights.json').read_text())
    base = 'https://api.github.com/repos/' + manifest['repository']
    session = requests.Session()
    session.headers.update({'Authorization': 'Bearer ' + github_token(),
                            'Accept': 'application/vnd.github+json',
                            'X-GitHub-Api-Version': '2022-11-28'})
    response = session.get(base + '/releases?per_page=100', timeout=30)
    assert response.status_code == 200, f'Release lookup HTTP {response.status_code}'
    release = next((r for r in response.json() if r['tag_name'] == manifest['release_tag']), None)
    if release is None:
        response = session.post(base + '/releases', json={
            'tag_name': manifest['release_tag'],
            'target_commitish': subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
            'name': 'CodeMA original trained DeBERTa checkpoints', 'draft': True,
            'body': 'Original, unconverted DeBERTa weights: final seeds 13/42/2026 and both learning-rate-search checkpoints. Identity and SHA256: encoder-weights-manifest.json and snapshot/encoder_weights.json. No inference or retraining. Commercial API stayed disabled.'}, timeout=30)
        assert response.status_code == 201, f'Release creation HTTP {response.status_code}'
        release = response.json()
    release_id = release['id']
    upload_url = release['upload_url'].split('{')[0]
    state_path = ROOT / 'runs/server_setup/encoder_weight_upload_progress.json'
    state = {'release_id': release_id, 'release_url': release['html_url'], 'files': {}}

    def save():
        temporary = state_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(state, indent=2) + '\n')
        temporary.replace(state_path)

    def asset_list():
        response = session.get(base + f'/releases/{release_id}/assets?per_page=100', timeout=30)
        assert response.status_code == 200
        return {asset['name']: asset for asset in response.json()}

    assets = asset_list()
    if 'encoder-weights-manifest.json' not in assets:
        response = session.post(upload_url, params={'name': 'encoder-weights-manifest.json'},
                                data=json.dumps(manifest, indent=2).encode(),
                                headers={'Content-Type': 'application/json'}, timeout=60)
        assert response.status_code == 201, f'Manifest upload HTTP {response.status_code}'
    for entry in manifest['files']:
        path = ROOT / entry['path']
        assert path.stat().st_size == entry['bytes'] and sha_file(path) == entry['sha256'], entry['checkpoint']
        asset = asset_list().get(entry['asset_name'])
        if asset is None:
            print('Uploading:', entry['checkpoint'], entry['bytes'], 'bytes', flush=True)
            with path.open('rb') as stream:
                response = session.post(upload_url, params={'name': entry['asset_name']}, data=stream,
                                        headers={'Content-Type': 'application/octet-stream',
                                                 'Content-Length': str(entry['bytes'])}, timeout=(30, 1800))
            assert response.status_code == 201, f"{entry['checkpoint']} upload HTTP {response.status_code}; inspect release asset state before resuming"
            asset = response.json()
        assert asset['state'] == 'uploaded' and asset['size'] == entry['bytes']
        if asset.get('digest'):
            assert asset['digest'] == 'sha256:' + entry['sha256'], 'GitHub digest mismatch.'
        print('Verifying by streamed download:', entry['checkpoint'], flush=True)
        digest = hashlib.sha256()
        size = 0
        with session.get(asset['url'], headers={'Accept': 'application/octet-stream'},
                         stream=True, timeout=(30, 180)) as response:
            assert response.status_code == 200, f'Asset download HTTP {response.status_code}'
            for block in response.iter_content(4 * 1024 * 1024):
                digest.update(block)
                size += len(block)
        assert size == entry['bytes'] and digest.hexdigest() == entry['sha256'], 'Download checksum mismatch.'
        state['files'][entry['checkpoint']] = {'asset_id': asset['id'], 'bytes': size,
                                               'sha256': digest.hexdigest(), 'download_verified': True}
        save()
        print('Uploaded and download-verified:', entry['checkpoint'], flush=True)
    response = session.patch(base + f'/releases/{release_id}', json={'draft': False}, timeout=30)
    assert response.status_code == 200, f'Release publication HTTP {response.status_code}'
    state['complete'] = True
    state['release_url'] = response.json()['html_url']
    save()
    print('All five original checkpoint assets published and verified:', state['release_url'], flush=True)


if __name__ == '__main__':
    try:
        main()
    except requests.RequestException as error:
        raise SystemExit(f'GitHub transfer failed ({type(error).__name__}); no credential or signed download URL printed. Inspect release state before resuming.') from None
