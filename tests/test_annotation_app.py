import csv
import json
import tempfile
import unittest
from pathlib import Path
from datetime import datetime, timezone
from scripts.import_claude_review import import_review
from tools.annotation_app.server import AnnotationStore, AppError, EDIT_FIELDS, STAMP_FIELDS, stamp


class AnnotationAppTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / 'config').mkdir()
        (self.root / 'config/intent_definitions.json').write_text(json.dumps({'card_arrival': 'When a card arrives.'}))
        self.folder = self.root / 'data/annotation'
        self.folder.mkdir(parents=True)
        self.original = [{'sample_id': 'sample_1', 'text': 'Weather, tomorrow? “Berlin”', **dict.fromkeys((*EDIT_FIELDS, *STAMP_FIELDS), ''), 'scope_status_first': 'secret'}, {'sample_id': 'sample_2', 'text': 'My card?', **dict.fromkeys((*EDIT_FIELDS, *STAMP_FIELDS), ''), 'scope_status_first': 'other'}]
        with (self.folder / 'first_pass.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(self.original[0]))
            writer.writeheader()
            writer.writerows(self.original)
        self.store = AnnotationStore(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def payload(self):
        row = self.store.rows('first_pass')['rows'][0]
        return {'dataset': 'first_pass', 'sample_id': row['sample_id'], 'version': row['_version'], 'fields': dict.fromkeys(EDIT_FIELDS, '')}

    def test_read_does_not_change_csv_or_expose_previous_annotations(self):
        before = (self.folder / 'first_pass.csv').read_bytes()
        row = self.store.rows('first_pass')['rows'][0]
        self.assertNotIn('scope_status_first', row)
        self.store.bootstrap()
        self.assertEqual(before, (self.folder / 'first_pass.csv').read_bytes())

    def test_autosave_draft_and_complete_preserves_source_and_other_rows(self):
        payload = self.payload()
        payload['fields']['scope_status'] = 'clearly_unsupported'
        result = self.store.save(payload)
        self.assertFalse(result['row']['_complete'])
        self.assertEqual(result['row']['annotator'], 'H.A.')
        self.assertIsNotNone(datetime.fromisoformat(result['row']['annotated_at']).tzinfo)
        payload['version'] = result['row']['_version']
        payload['fields'].update(domain_relation='unrelated', nearest_intent='not_applicable', rationale='Weather question; no banking service.')
        result = self.store.save(payload)
        self.assertTrue(result['row']['_complete'])
        _, actual = self.store.read('first_pass')
        self.assertEqual(actual[1], self.original[1])
        self.assertEqual(actual[0]['text'], self.original[0]['text'])
        self.assertEqual(actual[0]['scope_status_first'], 'secret')
        self.assertEqual(len(list((self.folder / '.local_ui/backups').glob('*.csv'))), 1)
        self.assertEqual(len((self.folder / '.local_ui/history.jsonl').read_text().splitlines()), 2)

    def test_unsupported_all_domains_allow_no_meaningful_nearest(self):
        for domain in ('banking', 'unrelated', 'uncertain'):
            payload = self.payload()
            payload['fields'].update(scope_status='clearly_unsupported', domain_relation=domain,
                                     nearest_intent='not_applicable', rationale='No meaningful intent comparison.')
            self.assertTrue(self.store.save(payload)['row']['_complete'])
        for scope in ('overlapping_supported', 'ambiguous'):
            payload = self.payload()
            payload['fields'].update(scope_status=scope, domain_relation='banking',
                                     nearest_intent='not_applicable', rationale='Test invalid combination.')
            with self.assertRaises(AppError):
                self.store.save(payload)

    def review_fixture(self):
        rows = []
        for source in self.original:
            row = {'sample_id': source['sample_id'], 'text': source['text'],
                   'review_status': 'approved', 'reviewed_at': '2026-10-07T12:00:00+02:00'}
            values = dict(scope_status='clearly_unsupported', domain_relation='banking',
                          nearest_intent='not_applicable', rationale='No meaningful comparison.')
            for prefix in ('reviewed_', 'claude_'):
                row.update({prefix + key: value for key, value in values.items()})
            rows.append(row)
        path = self.root / 'review.csv'
        self.write_review_fixture(path, rows)
        return path, rows

    def write_review_fixture(self, path, rows):
        with path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def test_import_preserves_evidence_and_human_review_time(self):
        path, review = self.review_fixture()
        original_bytes = (self.folder / 'first_pass.csv').read_bytes()
        manifest = import_review(self.root, path)
        self.assertEqual(manifest['rows'], 2)
        self.assertFalse(manifest['blind_consistency_performed'])
        rows = self.store.read('first_pass')[1]
        self.assertTrue(all(self.store.complete(row) for row in rows))
        self.assertEqual(rows[0]['annotated_at'], review[0]['reviewed_at'])
        self.assertEqual(rows[0]['annotator'], 'H.A.')
        self.assertEqual(rows[0]['scope_status_first'], 'secret')
        self.assertEqual(rows[0]['claude_scope_status'], review[0]['claude_scope_status'])
        backup = next((self.folder / 'import_evidence').glob('first_pass_before_import_*.csv'))
        self.assertEqual(backup.read_bytes(), original_bytes)

    def test_import_rejects_bad_identity_before_writing(self):
        path, rows = self.review_fixture()
        before = (self.folder / 'first_pass.csv').read_bytes()
        rows[1]['text'] = 'Changed query'
        self.write_review_fixture(path, rows)
        with self.assertRaises(ValueError):
            import_review(self.root, path)
        self.assertEqual((self.folder / 'first_pass.csv').read_bytes(), before)

    def test_stale_save_rejected(self):
        payload = self.payload()
        self.store.save(payload)
        before = (self.folder / 'first_pass.csv').read_bytes()
        with self.assertRaises(AppError) as error:
            self.store.save(payload)
        self.assertEqual(error.exception.status, 409)
        self.assertEqual(before, (self.folder / 'first_pass.csv').read_bytes())

    def test_invalid_nearest_rejected(self):
        for nearest in ('invented', 'not_applicable'):
            payload = self.payload()
            payload['fields']['nearest_intent'] = nearest
            with self.assertRaises(AppError):
                self.store.save(payload)

    def test_position_persists_without_annotating(self):
        self.store.position({'dataset': 'first_pass', 'sample_id': 'sample_2'})
        self.assertEqual(AnnotationStore(self.root).positions()['first_pass'], 'sample_2')
        self.assertEqual(self.store.read('first_pass')[1], self.original)

    def test_berlin_seasonal_offset(self):
        summer, summer_name = stamp(datetime(2026, 7, 1, tzinfo=timezone.utc))
        winter, winter_name = stamp(datetime(2026, 1, 1, tzinfo=timezone.utc))
        self.assertTrue(summer.endswith('+02:00'))
        self.assertEqual(summer_name, 'CEST')
        self.assertTrue(winter.endswith('+01:00'))
        self.assertEqual(winter_name, 'CET')


if __name__ == '__main__':
    unittest.main()
