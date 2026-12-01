"""Record which protected files were edited after each API run was archived, while Git history is available.

Re-run audits normally use the Git history to tell edits made after a run was archived from
changes during the run (frozen_source.changed_after_archive). A copy without that history,
such as a fresh public repository, cannot do this. This script runs the same Git check now and
writes the result to runs/post_archive_edits.json. Without the history, the audits accept exactly
the files listed there with exactly the recorded before and after hashes, and nothing else.

Run it only in the full-history repository, after the last edit to any listed file.
"""
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
import frozen_source  # noqa: E402


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protected_sets(folder):
    """The (name -> SHA-256) sets that the audit and the finalizer of one run check."""
    setup = json.loads((folder / 'setup_verification.json').read_text())
    for key in ('protected_original_files', 'source_sha256'):
        if isinstance(setup.get(key), dict):
            yield setup[key]


def main():
    records = {}
    for setup in sorted(ROOT.glob('runs/api_extension/*/setup_verification.json')):
        folder = setup.parent
        record = folder / 'evaluation_completion.json'
        if not record.is_file():
            continue
        expected = {}
        for group in protected_sets(folder):
            for name, digest in group.items():
                assert expected.setdefault(name, digest) == digest, f'Conflicting expected hash for {name}'
        changed = sorted(name for name, digest in expected.items()
                         if not (ROOT / name).is_file() or sha(ROOT / name) != digest)
        if not changed:
            continue
        commit = frozen_source.archive_commit(ROOT, expected, record, changed)
        records[str(record.relative_to(ROOT))] = {
            'archived_in_commit': commit,
            'files': {name: {'sha256_at_run': expected[name], 'sha256_after_edit': sha(ROOT / name)}
                      for name in changed}}
        print(f'{record.relative_to(ROOT)}: {len(changed)} file(s) edited after archive commit {commit[:7]}')
    head = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                          check=True).stdout.strip()
    out = ROOT / frozen_source.POST_ARCHIVE_RECORD
    out.write_text(json.dumps({
        'recorded_at': datetime.now(timezone.utc).isoformat(),
        'recorded_from': 'Working tree of the full-history repository purplyde/CodeMA, based on commit ' + head,
        'purpose': ('Files edited after an API run was archived, verified against the Git history. Audits use '
                    'this record only when that history is not available. The archive commits refer to the '
                    'full-history repository.'),
        'records': records}, indent=2) + '\n')
    print('Wrote', out.relative_to(ROOT))


if __name__ == '__main__':
    main()
