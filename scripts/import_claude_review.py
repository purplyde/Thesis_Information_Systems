"""Import human-reviewed Claude proposals without losing source data or provenance."""
import argparse
import csv
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.annotation_app.server import AnnotationStore, atomic_write, EDIT_FIELDS


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        if any(None in row or any(v is None for v in row.values()) for row in rows):
            raise ValueError('Malformed CSV rows.')
        return reader.fieldnames, rows


def import_review(root, source):
    root, source = Path(root), Path(source)
    store = AnnotationStore(root)
    original_path = store.path('first_pass')
    columns, originals = store.read('first_pass')
    review_columns, reviewed = read(source)
    required = {'sample_id', 'text', 'review_status', 'reviewed_at',
                *('reviewed_' + k for k in EDIT_FIELDS),
                *('claude_' + k for k in EDIT_FIELDS)}
    if not required.issubset(review_columns):
        raise ValueError('Review file is missing required fields.')
    lookup = {r['sample_id']: r for r in reviewed}
    if len(lookup) != len(reviewed) or set(lookup) != {r['sample_id'] for r in originals}:
        raise ValueError('Review IDs must uniquely match every source ID.')
    for row in originals:
        review = lookup[row['sample_id']]
        if row['text'] != review['text']:
            raise ValueError('Review query text differs from source.')
        if review['review_status'] not in ('approved', 'changed'):
            raise ValueError('All entries must have completed human review.')
        if datetime.fromisoformat(review['reviewed_at']).tzinfo is None:
            raise ValueError('Review timestamps must have a timezone.')
        updated = {**row, **{k: review['reviewed_' + k] for k in EDIT_FIELDS},
                   'annotator': 'H.A.', 'annotated_at': review['reviewed_at']}
        if not store.complete(updated):
            raise ValueError('Incomplete or invalid reviewed annotation: ' + row['sample_id'])
        alt = review.get('reviewed_alternative_intent', '')
        if alt and (alt not in store.labels or alt == updated['nearest_intent'] or updated['nearest_intent'] == 'not_applicable'):
            raise ValueError('Invalid reviewed alternative intent.')
    # Validate all rows before any mutation; preserve originals and immutable review evidence.
    evidence = store.folder / 'import_evidence'
    evidence.mkdir(parents=True, exist_ok=True)
    backup = evidence / ('first_pass_before_import_' + sha(original_path) + '.csv')
    if not backup.exists():
        shutil.copy2(original_path, backup)
    archive = evidence / ('claude_review_' + sha(source) + '.csv')
    if not archive.exists():
        shutil.copy2(source, archive)
    extra = [k for k in review_columns if k not in columns and k not in ('sample_id', 'text')]
    extra += [k for k in ('human_reviewed', 'scope_changed', 'domain_changed') if k not in columns + extra]
    output = []
    for row in originals:
        review = lookup[row['sample_id']]
        output.append({**row, **{k: review.get(k, '') for k in extra},
                       **{k: review['reviewed_' + k] for k in EDIT_FIELDS},
                       'annotator': 'H.A.', 'annotated_at': review['reviewed_at'],
                       'human_reviewed': 'True',
                       'scope_changed': str(review['reviewed_scope_status'] != review['claude_scope_status']),
                       'domain_changed': str(review['reviewed_domain_relation'] != review['claude_domain_relation'])})
    def write(f):
        writer = csv.DictWriter(f, fieldnames=columns + extra, lineterminator='\n')
        writer.writeheader()
        writer.writerows(output)
    atomic_write(original_path, write)
    evidence_files = [original_path, archive, backup]
    for name in ('first_pass_claude_proposals.csv', 'first_pass_claude_proposals_manifest.json', 'first_pass_claude_review_history.jsonl'):
        path = store.folder / name
        if path.exists():
            destination = evidence / (path.stem + '_' + sha(path) + path.suffix)
            if not destination.exists():
                shutil.copy2(path, destination)
            evidence_files.append(destination)
    manifest = {'method': 'Claude proposals followed by one human review of every entry',
                'blind_consistency_performed': False, 'independent_human_validation': False,
                'reviewer': 'H.A.', 'rows': len(output),
                'approved_entries': sum(r['review_status'] == 'approved' for r in reviewed),
                'changed_entries': sum(r['review_status'] == 'changed' for r in reviewed),
                'imported_at': datetime.now(ZoneInfo('Europe/Berlin')).isoformat(timespec='seconds'),
                'source_review_path': str(source), 'first_pass_sha256': sha(original_path),
                'archived_files_sha256': {str(p.relative_to(root)): sha(p) for p in evidence_files},
                'limitation': 'No repeated blind assessment or independent agreement estimate; anchoring and annotation errors may remain.'}
    atomic_write(store.folder / 'annotation_provenance.json', lambda f: json.dump(manifest, f, indent=2))
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(import_review(args.root, args.source), indent=2))
