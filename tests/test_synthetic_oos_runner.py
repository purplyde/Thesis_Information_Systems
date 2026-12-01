"""Synthetic banking-OOS runner: case loading, isolation, holds and analysis; no network or models."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from scripts import run_synthetic_oos as syn


class SyntheticOOSRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases, cls.source = syn.load_cases()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_cases_are_the_approved_rows_in_fixed_order(self):
        ids = [c['sample_id'] for c in self.cases]
        self.assertEqual(len(ids), 98)
        self.assertNotIn('synthetic_banking_oos_0042', ids)
        self.assertNotIn('synthetic_banking_oos_0065', ids)
        self.assertTrue(all(c['reference'] == syn.FALLBACK and c['scope'] == 'oos' and c['domain'] == 'banking'
                            for c in self.cases))
        self.assertEqual(ids, [c['sample_id'] for c in syn.load_cases()[0]])

    def test_changed_review_file_is_refused(self):
        shutil.copytree(syn.ROOT / syn.DATASET, self.root / syn.DATASET)
        path = self.root / syn.DATASET / 'human_review.csv'
        path.write_text(path.read_text().replace(',approved,', ',rejected,', 1))
        with self.assertRaisesRegex(RuntimeError, 'changed after export'):
            syn.load_cases(self.root)

    def test_api_requests_match_the_recorded_parent_requests(self):
        for group, (_, parent_id) in syn.API_GROUPS.items():
            m, ns, manifest, _ = syn.api_setup(group, self.cases, self.source)
            runtime = ns['APIRuntime'](manifest['profiles'][0]['settings'], syn.PHASE)
            for entry in manifest['profiles']:
                name = entry['key'].replace(':', '__')
                path = syn.ROOT / 'runs/api_extension' / parent_id / 'test' / parent_id / name / 'responses.jsonl'
                with path.open() as stream:
                    recorded = json.loads(stream.readline())
                body = runtime.prepare(ns['messages_for'](recorded['text'], entry['condition']), entry['condition'])['body']
                self.assertEqual(body, recorded['request']['body'], f'{group} {entry["key"]}')

    def test_api_groups_need_a_recorded_release(self):
        with self.assertRaisesRegex(RuntimeError, 'on hold'):
            syn.require_release('terra_low', self.root)
        hold = syn.folder(self.root) / 'execution_hold.json'
        syn.save_json(hold, {'hold': False, 'authorized_groups': ['terra_high'], 'direct_user_authorization': 'go'})
        with self.assertRaisesRegex(RuntimeError, 'on hold'):
            syn.require_release('terra_low', self.root)
        syn.require_release('terra_high', self.root)

    def test_changed_manifest_is_refused(self):
        path = self.root / 'group/manifest.json'
        syn.verify_or_save_manifest(path, {'a': 1})
        syn.verify_or_save_manifest(path, {'a': 1})
        with self.assertRaisesRegex(RuntimeError, 'changed since'):
            syn.verify_or_save_manifest(path, {'a': 2})

    def test_analysis_counts_invalid_as_failure_and_reads_only_its_folder(self):
        (self.root / 'runs').mkdir()
        (self.root / 'data').symlink_to(syn.ROOT / 'data')
        for name in ('banking77_main_v1', 'test', 'api_extension'):
            (self.root / 'runs' / name).symlink_to(syn.ROOT / 'runs' / name)
        profile = {'key': 'llama32:zs_enforced'}
        syn.save_json(syn.folder(self.root) / 'local/manifest.json', {'profiles': [profile]})
        rows = []
        for i, case in enumerate(self.cases):
            invalid, rejected = i < 3, i >= 10
            rows.append({'sample_id': case['sample_id'], 'text': case['text'], 'valid_response': not invalid,
                         'rejected': rejected and not invalid, 'failure_category': 'timeout' if invalid else None,
                         'parsed_intent': None if invalid else syn.FALLBACK if rejected else 'card_arrival'})
        out = syn.folder(self.root) / 'local/llama32__zs_enforced/responses.jsonl'
        out.parent.mkdir(parents=True)
        out.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        syn.analyse(self.root)
        import pandas as pd
        table = pd.read_csv(self.root / 'results/chapter4/synthetic_banking_oos_v4/oos_rejection.csv')
        row = table.iloc[0]
        self.assertEqual((row.n, row.rejected, row.invalid, row.assigned_supported_intent), (98, 88, 3, 7))
        self.assertEqual(row.frozen_banking_oos_n, 24)
        self.assertLess(row.ci_low, 88 / 98)
        self.assertGreater(row.ci_high, 88 / 98)


if __name__ == '__main__':
    unittest.main()
