"""Restore the original trained encoder weights from the GitHub release assets.

Uses GH_TOKEN, GITHUB_TOKEN or a Git credential helper when available; a public
repository also works without any credentials.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
AUTH_HINT = ('Check that the release exists and is public. If the repository is private, downloading '
             'needs GitHub read access: set GH_TOKEN or GITHUB_TOKEN, or configure a Git credential '
             'helper. Never commit the token.')


def sha_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def github_token(required=True):
    for key in ('GH_TOKEN', 'GITHUB_TOKEN'):
        if os.environ.get(key):
            return os.environ[key]
    remote = subprocess.run(['git', '-C', str(ROOT), 'remote', 'get-url', 'origin'],
                            capture_output=True, text=True)
    if remote.returncode == 0:
        parsed = urllib.parse.urlsplit(remote.stdout.strip())
        for value in (parsed.password, parsed.username):
            if value and urllib.parse.unquote(value).startswith(('github_pat_', 'ghp_', 'gho_', 'ghu_', 'ghs_')):
                return urllib.parse.unquote(value)
    environment = {**os.environ, 'GIT_TERMINAL_PROMPT': '0'}
    try:
        result = subprocess.run(['git', 'credential', 'fill'], input='protocol=https\nhost=github.com\n\n',
                                capture_output=True, text=True, env=environment, timeout=10)
        fields = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
        if result.returncode == 0 and fields.get('password'):
            return fields['password']
    except subprocess.TimeoutExpired:
        pass
    if not required:
        return None
    raise RuntimeError(AUTH_HINT)


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, url):
        if urllib.parse.urlsplit(url).scheme != 'https':
            raise RuntimeError('Refusing an insecure download redirect.')
        redirected = super().redirect_request(request, response, code, message, headers, url)
        if redirected is not None and urllib.parse.urlsplit(url).netloc != urllib.parse.urlsplit(request.full_url).netloc:
            redirected.remove_header('Authorization')
        return redirected


def open_github(url, token, binary=False):
    parsed = urllib.parse.urlsplit(url)
    assert parsed.scheme == 'https' and parsed.hostname == 'api.github.com'
    headers = {'Accept': 'application/octet-stream' if binary else 'application/vnd.github+json',
               'X-GitHub-Api-Version': '2022-11-28', 'User-Agent': 'CodeMA-weight-restoration'}
    if token:
        headers['Authorization'] = 'Bearer ' + token
    request = urllib.request.Request(url, headers=headers)
    return urllib.request.build_opener(SafeRedirect()).open(request, timeout=120)


def weight_path(entry, destination):
    name = PurePosixPath(entry['path'])
    assert not name.is_absolute() and '..' not in name.parts
    assert name.parts[:2] == ('models', 'encoder') and name.name == 'model.safetensors'
    path = destination / entry['path']
    assert path.parent.resolve().is_relative_to(destination.resolve())
    return path


def download(entry, asset, destination, token):
    path = weight_path(entry, destination)
    if path.exists() or path.is_symlink():
        assert path.is_file() and not path.is_symlink() and path.stat().st_size == entry['bytes'] and sha_file(path) == entry['sha256'], f'Existing file differs; refusing overwrite: {path}'
        print('Already present and verified:', entry['checkpoint'], flush=True)
        return
    assert asset['state'] == 'uploaded' and asset['size'] == entry['bytes']
    if asset.get('digest'):
        assert asset['digest'] == 'sha256:' + entry['sha256']
    path.parent.mkdir(parents=True, exist_ok=True)
    assert shutil.disk_usage(path.parent).free > entry['bytes'] + 256 * 1024 * 1024, 'Insufficient free space.'
    partial = path.with_suffix('.safetensors.partial')
    assert not partial.exists() and not partial.is_symlink(), f'Inspect interrupted partial file first: {partial}'
    digest = hashlib.sha256()
    size = 0
    created = False
    try:
        with partial.open('xb') as output:
            created = True
            with open_github(asset['url'], token, binary=True) as response:
                while block := response.read(4 * 1024 * 1024):
                    size += len(block)
                    assert size <= entry['bytes'], 'Unexpected download size.'
                    digest.update(block)
                    output.write(block)
        assert size == entry['bytes'] and digest.hexdigest() == entry['sha256'], 'Downloaded weight checksum mismatch.'
        partial.replace(path)
    finally:
        if created and partial.exists():
            partial.unlink()
    print('Restored and SHA256 verified:', entry['checkpoint'], flush=True)


def restore(manifest, destination, only=None, verify_only=False):
    entries = [entry for entry in manifest['files'] if only is None or entry['checkpoint'] in only]
    if only:
        assert set(only) == {entry['checkpoint'] for entry in entries}, 'Unknown checkpoint name.'
    missing = []
    for entry in entries:
        path = weight_path(entry, destination)
        if path.exists() or path.is_symlink():
            assert path.is_file() and not path.is_symlink() and path.stat().st_size == entry['bytes'] and sha_file(path) == entry['sha256'], f'Existing checkpoint differs: {path}'
            print('Verified:', entry['checkpoint'], flush=True)
        else:
            missing.append(entry)
    if verify_only:
        assert not missing, 'Missing checkpoints: ' + ', '.join(entry['checkpoint'] for entry in missing)
        return
    if not missing:
        return
    token = github_token(required=False)
    url = f"https://api.github.com/repos/{manifest['repository']}/releases/tags/{manifest['release_tag']}"
    try:
        with open_github(url, token) as response:
            release = json.load(response)
    except urllib.error.HTTPError as error:
        if error.code in (401, 403, 404):
            raise RuntimeError(f'GitHub release {manifest["release_tag"]} is not reachable (HTTP {error.code}). '
                               + AUTH_HINT) from error
        raise
    assets = {asset['name']: asset for asset in release['assets']}
    required = sum(entry['bytes'] for entry in missing)
    assert shutil.disk_usage(destination).free > required + 256 * 1024 * 1024, 'Insufficient space for selected checkpoints.'
    for entry in missing:
        assert entry['asset_name'] in assets, 'Release asset missing: ' + entry['asset_name']
        download(entry, assets[entry['asset_name']], destination, token)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', nargs='+', help='For example: seed_13 seed_42 seed_2026')
    parser.add_argument('--verify-only', action='store_true', help='Check existing files without network access.')
    arguments = parser.parse_args()
    manifest = json.loads((ROOT / 'snapshot/encoder_weights.json').read_text())
    try:
        restore(manifest, ROOT, arguments.only, arguments.verify_only)
    except urllib.error.HTTPError as error:
        raise SystemExit(f'GitHub download failed with HTTP {error.code}; check repository read access.') from None
    except urllib.error.URLError:
        raise SystemExit('GitHub download connection failed; retry later. Original files remain untouched.') from None


if __name__ == '__main__':
    main()
