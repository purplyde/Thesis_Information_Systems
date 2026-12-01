"""Build the two llama.cpp servers the frozen study used, from source, when they are missing.

The frozen run used llama.cpp at one pinned commit in two builds:
  .runtime/llama.cpp/              unpatched, for every local model except GPT-OSS
  .runtime/llama.cpp-diagnostics/  the same commit plus the parser patch in
                                   config/backend_patches/, for GPT-OSS
The packed builds in snapshot/*.part* are not part of the public repository, because they
contain third-party binaries. This script rebuilds the same source with the original cmake
settings instead. A rebuilt server has a different SHA-256 than the frozen one, so runs
with it count as a reproduction and the difference is recorded.

Needs Linux, an NVIDIA GPU, the CUDA toolkit (nvcc), cmake, git and a C++ compiler.
Downloads only the llama.cpp source from GitHub. Runs no model.

    python scripts/build_llama_server.py            # build whatever is missing
    python scripts/build_llama_server.py --check    # only report what is missing
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = 'https://github.com/ggml-org/llama.cpp'
PATCH = 'config/backend_patches/gptoss-final-format-header.patch'
# Original settings, read from the frozen build's CMakeCache.txt on the GPU server. The web UI
# is left out because its prebuilt files would be downloaded from outside GitHub; the study
# only uses the HTTP API.
CMAKE_FLAGS = ['-DGGML_CUDA=ON', '-DCMAKE_BUILD_TYPE=Release', '-DLLAMA_CURL=OFF', '-DLLAMA_USE_PREBUILT_UI=OFF']
BUILDS = {'llama.cpp': None, 'llama.cpp-diagnostics': PATCH}


class BuildUnavailable(RuntimeError):
    """This machine cannot build llama.cpp with CUDA; the message says what is missing."""


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pinned_revision(root=ROOT):
    config = json.loads((Path(root) / 'config/local.json').read_text())
    revisions = {m['backend_revision'].split()[0] for m in config['local_models'] if m.get('backend') == 'llama.cpp'}
    assert len(revisions) == 1, f'Expected one pinned llama.cpp revision, found {sorted(revisions)}'
    return revisions.pop()


def server_path(root, name):
    return Path(root) / '.runtime' / name / 'build' / 'bin' / 'llama-server'


def missing_builds(root=ROOT):
    return [name for name in BUILDS if not server_path(root, name).is_file()]


def nvcc():
    found = shutil.which('nvcc')
    if found:
        return found
    for candidate in sorted(Path('/usr/local').glob('cuda*/bin/nvcc'), reverse=True):
        return str(candidate)
    return None


def cuda_architectures():
    """The GPU's compute capability, for example 75 on the Quadro RTX 8000 of the frozen run."""
    if os.environ.get('CODEMA_CUDA_ARCHITECTURES'):
        return os.environ['CODEMA_CUDA_ARCHITECTURES']
    out = subprocess.run(['nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader'],
                         capture_output=True, text=True, check=True).stdout.split()
    return ';'.join(sorted({c.replace('.', '') for c in out})) or 'native'


def requirements():
    """Return what this machine lacks for a CUDA build, as readable strings (empty if nothing)."""
    lacking = []
    if platform.system() != 'Linux':
        lacking.append(f'Linux (this machine runs {platform.system()})')
    if not shutil.which('nvidia-smi'):
        lacking.append('an NVIDIA GPU with its driver (nvidia-smi)')
    if not nvcc():
        lacking.append('the CUDA toolkit (nvcc)')
    for tool, label in (('cmake', 'cmake'), ('git', 'git')):
        if not shutil.which(tool):
            lacking.append(label)
    if not (shutil.which('c++') or shutil.which('g++')):
        lacking.append('a C++ compiler (g++)')
    return lacking


def run(command, cwd, log):
    log.write(f'$ {" ".join(map(str, command))}\n')
    log.flush()
    result = subprocess.run(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'Command failed ({result.returncode}): {" ".join(map(str, command))}. See {log.name}.')


def build(root=ROOT, names=None, say=print):
    """Build the missing servers. Raises BuildUnavailable if this machine cannot build them."""
    root = Path(root)
    names = missing_builds(root) if names is None else list(names)
    if not names:
        return []
    lacking = requirements()
    if lacking:
        raise BuildUnavailable(
            'Local model runs need the llama.cpp server, which is built from source on this machine. '
            'Missing here: ' + ', '.join(lacking) + '. The saved results need none of this; only new '
            'local model runs do. Alternatively set LLAMA_SERVER to an existing llama-server built at '
            'llama.cpp commit ' + pinned_revision(root) + '.')
    revision = pinned_revision(root)
    flags = CMAKE_FLAGS + [f'-DCMAKE_CUDA_ARCHITECTURES={cuda_architectures()}',
                           f'-DCMAKE_CUDA_COMPILER={nvcc()}']
    jobs = str(min(8, os.cpu_count() or 1))
    records = []
    for name in names:
        source = root / '.runtime' / name
        if source.exists() and any(source.iterdir()):
            raise BuildUnavailable(f'{source} exists but has no build/bin/llama-server. Remove that folder '
                                   'to rebuild it, or finish the build there.')
        source.mkdir(parents=True, exist_ok=True)
        patch = BUILDS[name]
        say(f'Building llama.cpp {revision[:7]}{" with the GPT-OSS parser patch" if patch else ""} in '
            f'.runtime/{name} (a few minutes) ...')
        started = time.time()
        with (root / '.runtime' / f'{name}-build.log').open('w') as log:
            run(['git', 'init', '-q'], source, log)
            run(['git', 'remote', 'add', 'origin', REPOSITORY], source, log)
            run(['git', 'fetch', '-q', '--depth', '1', 'origin', revision], source, log)
            run(['git', '-c', 'advice.detachedHead=false', 'checkout', '-q', 'FETCH_HEAD'], source, log)
            head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=source, capture_output=True, text=True,
                                  check=True).stdout.strip()
            assert head == revision, f'Checked out {head}, expected {revision}'
            if patch:
                run(['git', 'apply', '--check', str(root / patch)], source, log)
                run(['git', 'apply', str(root / patch)], source, log)
            run(['cmake', '-B', 'build', *flags], source, log)
            run(['cmake', '--build', 'build', '--target', 'llama-server', '-j', jobs], source, log)
        binary = server_path(root, name)
        assert binary.is_file(), f'Build finished without {binary}'
        record = {
            'built_at': datetime.now(timezone.utc).isoformat(), 'host': platform.node(),
            'repository': REPOSITORY, 'revision': revision,
            'patch': patch, 'patch_sha256': sha(root / patch) if patch else None,
            'cmake_flags': flags, 'seconds': round(time.time() - started),
            'llama_server_sha256': sha(binary),
            'note': 'Rebuilt from source; differs by hash from the frozen build, so runs count as a reproduction.'}
        (source / 'source_build.json').write_text(json.dumps(record, indent=2) + '\n')
        records.append(record)
        say(f'  Built .runtime/{name}/build/bin/llama-server in {record["seconds"]} s.')
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check', action='store_true', help='Only report what is missing.')
    arguments = parser.parse_args()
    missing = missing_builds()
    print('Missing builds:', ', '.join(missing) or 'none')
    if arguments.check:
        lacking = requirements()
        print('This machine can build them.' if not lacking else 'Missing to build them: ' + ', '.join(lacking))
        return
    try:
        build(names=missing)
    except BuildUnavailable as error:
        raise SystemExit(str(error)) from None


if __name__ == '__main__':
    main()
