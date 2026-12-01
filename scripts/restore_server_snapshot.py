"""Verify a clone and restore its archived environment/backends using stdlib + zstd.

Run with an existing Python 3.11 interpreter, not the archived ma_env interpreter.
No installation, administrator rights, API calls, training or inference occurs.

snapshot/manifest.json is the inventory of the whole repository as of the 2026-10-18
snapshot. Files have legitimately changed since (Terra exports, the notebook restructure),
so this tool verifies only what it restores: the archive parts listed in
snapshot/backends.json and snapshot/python-environment.json.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
import threading

ROOT = Path(__file__).resolve().parents[1]


def sha_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def verify_files(files):
    for name, expected in files.items():
        path = ROOT / name
        if 'symlink' in expected:
            assert path.is_symlink() and os.readlink(path) == expected['symlink'], name
        else:
            assert path.is_file() and not path.is_symlink(), f'Missing file: {name}'
            assert path.stat().st_size == expected['bytes'] and sha_file(path) == expected['sha256'], f'Hash mismatch: {name}'
    print(f'Verified {len(files)} files/links.', flush=True)


def parts_present(group):
    """True if every archive part of ``group`` is in this repository."""
    manifest = json.loads((ROOT / 'snapshot' / f'{group}.json').read_text())
    return all((ROOT / part['path']).is_file() for part in manifest['parts'])


def verify_parts(group):
    manifest = json.loads((ROOT / 'snapshot' / f'{group}.json').read_text())
    missing = [part['path'] for part in manifest['parts'] if not (ROOT / part['path']).is_file()]
    if missing:
        raise FileNotFoundError(
            f'{len(missing)} of {len(manifest["parts"])} archive parts for {group} are not in this repository. '
            'The public repository leaves them out because they contain third-party binaries. Local model '
            'runs build llama.cpp from source instead (scripts/build_llama_server.py). The parts are '
            'available from the author on request.')
    for part in manifest['parts']:
        path = ROOT / part['path']
        assert path.is_file() and path.stat().st_size == part['bytes'] and sha_file(path) == part['sha256'], part['path']
    print(f'Verified {len(manifest["parts"])} archive parts: {group}.', flush=True)
    return manifest


def restore(group, replace):
    manifest = verify_parts(group)
    parts = manifest['parts']
    target = ROOT / manifest['root']
    if target.exists() and any(target.iterdir()) and not replace:
        raise RuntimeError(f'{target} already exists. Use --verify-restored to check it; --replace explicitly permits overwriting snapshot files.')
    process = subprocess.Popen(['zstd', '--quiet', '--decompress', '--stdout'],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    errors = []

    def feed():
        try:
            for part in parts:
                with (ROOT / part['path']).open('rb') as stream:
                    shutil.copyfileobj(stream, process.stdin, length=1024 * 1024)
        except BaseException as error:
            errors.append(error)
        finally:
            process.stdin.close()

    thread = threading.Thread(target=feed, daemon=True)
    thread.start()
    try:
        with tarfile.open(fileobj=process.stdout, mode='r|') as archive:
            for member in archive:
                name = PurePosixPath(member.name)
                assert not name.is_absolute() and '..' not in name.parts
                assert name.parts and name.parts[0] == manifest['root']
                path = ROOT / member.name
                # Reject writes through symlink ancestors, including links restored earlier.
                assert path.parent.resolve().is_relative_to(ROOT.resolve()), member.name
                if member.isdir():
                    path.mkdir(parents=True, exist_ok=True)
                elif member.issym():
                    expected = manifest['files'][member.name]
                    assert expected.get('symlink') == member.linkname
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if path.is_symlink() or path.exists():
                        path.unlink()
                    os.symlink(member.linkname, path)
                elif member.isfile():
                    assert member.name in manifest['files']
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if path.is_symlink():
                        path.unlink()
                    with archive.extractfile(member) as source, path.open('wb') as output:
                        shutil.copyfileobj(source, output, length=1024 * 1024)
                    path.chmod(member.mode)
                    os.utime(path, (member.mtime, member.mtime))
                elif member.islnk():
                    link = ROOT / member.linkname
                    assert link.resolve().is_relative_to(ROOT.resolve()) and link.is_file()
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if path.exists() or path.is_symlink():
                        path.unlink()
                    os.link(link, path)
                else:
                    raise RuntimeError(f'Unsupported archive entry: {member.name}')
        thread.join()
        assert process.wait() == 0 and not errors, errors
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait()
    verify_files(manifest['files'])
    print(f'Restored {group}.', flush=True)


def main():
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument('--restore', nargs='+', choices=['backends', 'python-environment'])
    arguments.add_argument('--verify-restored', action='store_true')
    arguments.add_argument('--replace', action='store_true')
    options = arguments.parse_args()
    for group in ('backends', 'python-environment'):
        verify_parts(group)
    for group in options.restore or []:
        restore(group, options.replace)
    if options.verify_restored:
        for group in ('backends', 'python-environment'):
            verify_files(json.loads((ROOT / f'snapshot/{group}.json').read_text())['files'])
    print('Base-model weights and credentials are excluded. Trained encoder weights have a separate release recovery tool: scripts/restore_encoder_weights.py. Read docs/RESTORE.md.')


if __name__ == '__main__':
    main()
