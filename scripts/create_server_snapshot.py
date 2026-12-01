"""Archive the existing user environment/backends; never install or alter them."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
DEST = ROOT / 'snapshot'
DEST.mkdir(exist_ok=True)
CHUNK = 48 * 1024 * 1024


def sha_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def archive(name, folder):
    result = {'root': folder, 'parts': [], 'uncompressed_source_bytes': 0}
    files = {}
    for base, dirs, names in os.walk(folder):
        if '.git' in dirs:
            dirs.remove('.git')
        for entry in names + [d for d in dirs if Path(base, d).is_symlink()]:
            path = Path(base, entry)
            if path.is_symlink():
                files[str(path)] = {'symlink': os.readlink(path)}
            elif path.is_file():
                files[str(path)] = {'bytes': path.stat().st_size, 'sha256': sha_file(path)}
                result['uncompressed_source_bytes'] += path.stat().st_size
    command = ['tar', '--exclude=*/.git', '-cf', '-', folder]
    tar = subprocess.Popen(command, stdout=subprocess.PIPE)
    compressor = subprocess.Popen(['zstd', '-8', '-T4', '--quiet', '--stdout'],
                                  stdin=tar.stdout, stdout=subprocess.PIPE)
    tar.stdout.close()
    number = 0
    while True:
        first = compressor.stdout.read(1024 * 1024)
        if not first:
            break
        number += 1
        path = DEST / f'{name}.tar.zst.part{number:04d}'
        assert not path.exists(), f'Preserve existing archive: {path}'
        size = len(first)
        with path.open('xb') as output:
            output.write(first)
            while size < CHUNK:
                block = compressor.stdout.read(min(1024 * 1024, CHUNK - size))
                if not block:
                    break
                output.write(block)
                size += len(block)
        result['parts'].append({'path': str(path.relative_to(ROOT)),
                                'bytes': size, 'sha256': sha_file(path)})
        print(name, 'part', number, 'bytes', size, flush=True)
    assert compressor.wait() == 0 and tar.wait() == 0
    result['files'] = files
    (DEST / f'{name}.json').write_text(json.dumps(result, indent=2) + '\n')
    print(name, 'complete:', len(files), 'files', flush=True)


if __name__ == '__main__':
    archive('backends', '.runtime')
    archive('python-environment', 'ma_env')
