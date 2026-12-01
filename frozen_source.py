"""Load the frozen study code from chapter4_frozen.py and prove it is unchanged.

The protocol in runs/banking77_main_v1/protocol.json stores a fingerprint of the frozen
notebook's code cells. cells() splits chapter4_frozen.py back into those cells, and
verify() checks them against both that fingerprint and the archived notebook. load()
runs them in a fresh namespace, the way the notebook used to, while guard() keeps
frozen input files byte-identical.
"""
import hashlib
import json
import os
import re
import subprocess
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FROZEN = 'chapter4_frozen.py'
PROTOCOL = 'runs/banking77_main_v1/protocol.json'
ARCHIVED_NOTEBOOK = 'runs/banking77_main_v1/archive/empirical_chapter4.ipynb'
CODE_KEY = 'empirical_chapter4.ipynb:code'
MARKER = re.compile(r'^# %% \[frozen cell (\d+)\][^\n]*\n', re.MULTILINE)
GUARD_MAX_BYTES = 64 * 1024**2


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


def cells(root=ROOT):
    text = (Path(root) / FROZEN).read_text()
    marks = list(MARKER.finditer(text))
    require([int(m.group(1)) for m in marks] == list(range(1, len(marks) + 1)), f'{FROZEN}: cell markers out of order.')
    ends = [m.start() for m in marks[1:]] + [len(text)]
    # Each cell is written as "<marker>\n<source>\n" with one blank separator line.
    sources = [text[m.end():end] for m, end in zip(marks, ends)]
    return [s[:-2] if s.endswith('\n\n') else s[:-1] for s in sources[:-1]] + [sources[-1][:-1]]


def code_digest(sources):
    """Same normalisation and digest as the frozen protocol_inputs() and the Terra runners."""
    normalized = [re.sub(r'^(STAGE|RUN_GPT_6_1_SOL) = .*$', lambda m: m.group(1) + ' = <execution control>',
                         s, flags=re.MULTILINE) for s in sources]
    canonical = json.dumps(normalized, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def notebook_cells(path):
    return [''.join(c['source']) for c in read(path)['cells'] if c['cell_type'] == 'code']


def verify(root=ROOT):
    """Return (protocol, cells) once the protocol checksum and frozen code are confirmed."""
    root = Path(root)
    path = root / PROTOCOL
    protocol = read(path)
    require(sha(path) == read(path.with_name('protocol_hash.json'))['sha256'], 'Frozen protocol modified.')
    sources = cells(root)
    require(code_digest(sources) == protocol['hashes'][CODE_KEY],
            f'{FROZEN} no longer matches the frozen code fingerprint.')
    require(sources == notebook_cells(root / ARCHIVED_NOTEBOOK), f'{FROZEN} differs from the archived notebook.')
    return protocol, sources


def protected_files(root, protocol):
    root = Path(root)
    names = {n for n in protocol['hashes'] if n != CODE_KEY} | {
        str(p.relative_to(root)) for p in (root / 'data/manifests').glob('*') if p.is_file()}
    return sorted(root / n for n in names)


@contextmanager
def guard(root, protocol, changes):
    """Restore any frozen input the code rewrites; append what it tried to write to changes."""
    before = {}
    for path in protected_files(root, protocol):
        if path.is_file():
            stat = path.stat()
            before[path] = (path.read_bytes() if stat.st_size <= GUARD_MAX_BYTES else None, stat.st_size, stat.st_mtime_ns)
    try:
        yield
    finally:
        for path, (content, size, mtime) in before.items():
            if not path.is_file():
                require(content is not None, f'Large frozen input removed: {path}')
                path.write_bytes(content)
                changes.append({'path': str(path.relative_to(root)), 'change': 'deleted; restored'})
            elif content is None:
                stat = path.stat()
                require((stat.st_size, stat.st_mtime_ns) == (size, mtime), f'Large frozen input changed: {path}')
            else:
                new = path.read_bytes()
                if new != content:
                    path.write_bytes(content)
                    changes.append({'path': str(path.relative_to(root)), 'change': 'rewritten; restored',
                                    'attempted': new.decode(errors='replace')})


def load(root=ROOT, stage='prepare', capture=None):
    """Run the frozen cells; returns (namespace, protocol, attempted changes to frozen inputs).

    protocol_inputs() is wrapped so its code fingerprint comes from chapter4_frozen.py,
    because empirical_chapter4.ipynb now holds only method calls. All other hashes are
    computed by the frozen function itself.
    """
    root = Path(root)
    protocol, sources = verify(root)
    os.chdir(root)
    os.environ['MA_STAGE'] = stage
    ns = {'__name__': '__chapter4_frozen__', '__file__': str(root / FROZEN)}
    changes = []
    code = compile('\n\n'.join(sources), str(root / FROZEN), 'exec')
    with guard(root, protocol, changes):
        if capture is None:
            exec(code, ns)
        else:
            with capture:
                exec(code, ns)
    frozen_inputs = ns['protocol_inputs']

    def protocol_inputs():
        hashes = frozen_inputs()
        hashes[CODE_KEY] = code_digest(sources)
        return hashes

    ns['protocol_inputs'] = protocol_inputs
    return ns, protocol, changes


# The Terra and Sol runners were edited once, when the notebook code moved here: their check
# of the root notebook became a check of chapter4_frozen.py. Audits of completed runs accept
# exactly that edit on top of the runner archived with each run, and nothing else.
RUNNER_MIGRATION = [
    ("""    for path in (archived, root / 'empirical_chapter4.ipynb'):
        require(code_hash(read(path)) == protocol['hashes']['empirical_chapter4.ipynb:code'],
                f'Frozen notebook code differs: {path}')
""", """    require(code_hash(notebook) == protocol['hashes']['empirical_chapter4.ipynb:code'],
            f'Frozen notebook code differs: {archived}')
    # The study code now runs from chapter4_frozen.py; confirm it is the same frozen code.
    frozen_source.verify(root)
"""),
    ("ROOT = Path(__file__).resolve().parents[1]\n",
     "ROOT = Path(__file__).resolve().parents[1]\nsys.path.insert(0, str(ROOT))\nimport frozen_source  # noqa: E402\n"),
]


def as_saved(provenance, saved):
    """Map an API runner's input check onto one saved by a run made without encoder weights.

    The API runners skip absent encoder weights as unused and verify present ones against the
    frozen hashes. Weights downloaded later are therefore already checked; they are listed as
    unused again only where the saved run listed them so, and nothing else is relaxed.
    """
    unused = saved.get('unused_missing_encoder_inputs', {})
    current = {**provenance, 'verified_parent_inputs': dict(provenance['verified_parent_inputs']),
               'unused_missing_encoder_inputs': dict(provenance.get('unused_missing_encoder_inputs', {}))}
    for name, note in unused.items():
        if name in current['verified_parent_inputs']:
            del current['verified_parent_inputs'][name]
            current['unused_missing_encoder_inputs'][name] = note
    return current


def changed_after_archive(root, expected, record):
    """Return the files in ``expected`` (name -> SHA-256) that differ now but not when the run was archived.

    A completed run is archived by the commit that first added ``record``. A file that still had
    its expected hash in that commit was untouched by the run; any later, committed edit is
    returned for disclosure. A file that already differed there, or an edit Git cannot place,
    raises, so re-running an audit years later checks the same thing it checked at completion.
    """
    root = Path(root)
    changed = sorted(name for name, digest in expected.items()
                     if not (root / name).is_file() or hashlib.sha256((root / name).read_bytes()).hexdigest() != digest)
    if not changed:
        return []
    try:
        archive_commit(root, expected, record, changed)
    except RuntimeError as error:
        # Without the full history (for example a fresh public copy), fall back to the record
        # that this same Git check wrote while the history was available.
        if not placed_by_record(root, expected, record, changed):
            raise error
    return changed


POST_ARCHIVE_RECORD = 'runs/post_archive_edits.json'


def placed_by_record(root, expected, record, changed):
    """True if runs/post_archive_edits.json lists every changed file with the same before and after hashes."""
    path = Path(root) / POST_ARCHIVE_RECORD
    if not path.is_file():
        return False
    entry = json.loads(path.read_text())['records'].get(str(Path(record).relative_to(root)))
    if not entry:
        return False
    for name in changed:
        listed = entry['files'].get(name)
        current = (Path(root) / name).read_bytes() if (Path(root) / name).is_file() else None
        if (not listed or listed['sha256_at_run'] != expected[name] or current is None
                or listed['sha256_after_edit'] != hashlib.sha256(current).hexdigest()):
            return False
    return True


def archive_commit(root, expected, record, changed):
    """Return the commit that archived ``record`` after checking ``changed`` still matched ``expected`` there."""
    root = Path(root)
    git = ['git', '-C', str(root)]
    try:
        log = subprocess.run([*git, 'log', '--diff-filter=A', '--format=%H', '--', str(Path(record).relative_to(root))],
                             capture_output=True, text=True, check=True).stdout.split()
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError('Files changed since the run; telling later edits from changes during the run '
                           'needs the repository\'s Git history: ' + ', '.join(changed)) from error
    require(log, f'No commit archives {record}; cannot place later edits: ' + ', '.join(changed))
    commit = log[-1]
    for name in changed:
        shown = subprocess.run([*git, 'show', f'{commit}:{name}'], capture_output=True)
        require(shown.returncode == 0 and hashlib.sha256(shown.stdout).hexdigest() == expected[name],
                f'{name} already differed when the run was archived ({commit[:7]}).')
    return commit


def runner_matches(current, archived, expected_sha):
    """True if the runner is the archived one, or the archived one plus RUNNER_MIGRATION."""
    if sha(current) == expected_sha:
        return True
    if sha(archived) != expected_sha:
        return False
    text = Path(archived).read_text()
    for old, new in RUNNER_MIGRATION:
        if text.count(old) != 1:
            return False
        text = text.replace(old, new)
    return Path(current).read_text() == text
