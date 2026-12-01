"""Terra supplement tests use frozen artifacts and mocks; no API or model calls."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from scripts import run_terra_api as sol


class TerraRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol, cls.notebook, cls.pilot, cls.provenance = sol.load_study()
        cls.prices = sol.read(sol.ROOT / 'config/terra_api_prices.json')

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.ns = sol.namespace(self.protocol, self.notebook, self.folder,
                                self.prices, {'scope': 'constructed test client'})

    def test_only_api_definitions_and_profiles_are_loaded(self):
        self.assertNotIn('LocalRuntime', self.ns)
        self.assertNotIn('EncoderRuntime', self.ns)
        self.assertNotIn('evaluate_all', self.ns)
        self.assertNotIn('freeze_protocol', self.ns)
        original = copy.deepcopy(self.protocol)
        profiles = sol.entries(self.protocol)
        self.assertEqual(len(profiles), 3)
        self.assertTrue(all(e['model_id'] == 'api' for e in profiles))
        self.assertEqual(self.protocol, original)
        self.assertTrue(all(e['status'] == 'unresolved' for e in self.protocol['profiles']
                            if e['model_id'] == 'api'))

    def test_prompts_match_original_local_requests_for_all_conditions(self):
        runtime = self.ns['APIRuntime'](sol.entries(self.protocol)[0]['settings'], 'pilot')
        for condition in sol.CONDITIONS:
            key = 'phi4:' + condition
            fingerprint = self.protocol['pilot']['profiles'][key]['fingerprint']
            path = sol.ROOT / 'runs/pilot' / fingerprint / key.replace(':', '__') / 'responses.jsonl'
            with path.open() as stream:
                row = json.loads(stream.readline())
            messages = self.ns['messages_for'](row['text'], condition)
            self.assertEqual(messages, row['request']['body']['messages'])
            prepared = runtime.prepare(messages, condition)
            body = prepared['body']
            self.assertEqual(body['input'][0]['content'][0]['text'], messages[0]['content'])
            self.assertEqual(body['input'][1:], messages[1:])
            self.assertEqual(body['reasoning'], {'effort': 'low'})
            self.assertEqual(body['model'], 'gpt-6.1-terra')
            self.assertEqual(body['max_output_tokens'], 4096)
            self.assertFalse(body['store'])
            if condition == 'zs_prompt_only':
                self.assertNotIn('text', body)
            else:
                self.assertEqual(body['text']['format']['schema'], self.protocol['prompts']['schema'])

    def test_completed_and_interrupted_first_attempts_are_not_resubmitted(self):
        entry = sol.entries(self.protocol)[0]
        cases = sol.pd.DataFrame(self.pilot[:1])
        runtime = self.ns['APIRuntime'](entry['settings'], 'pilot')
        runtime.submit = Mock(return_value={'raw': json.dumps({'intent': cases.iloc[0].reference}),
                                           'usage': {'input_tokens': 20, 'output_tokens': 10}})
        rows = self.ns['run_condition'](runtime, entry, cases, 'pilot', 'fixture')
        self.assertEqual(runtime.submit.call_count, 1)
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]['success'])
        self.ns['run_condition'](runtime, entry, cases, 'pilot', 'fixture')
        self.assertEqual(runtime.submit.call_count, 1)
        path = self.folder / 'pilot/fixture/api__zs_enforced/responses.jsonl'
        path.unlink()  # Simulate a crash after submission but before recording a response.
        rows = self.ns['run_condition'](runtime, entry, cases, 'pilot', 'fixture')
        self.assertEqual(runtime.submit.call_count, 1)
        self.assertTrue(rows[0]['interrupted_unknown'])
        self.assertEqual(rows[0]['failure_category'], 'transport_failure')

    def test_changed_parent_protocol_is_rejected(self):
        with patch.object(sol, 'sha', return_value='incorrect checksum'):
            with self.assertRaisesRegex(RuntimeError, 'Parent protocol checksum mismatch'):
                sol.load_study()

    def test_extension_manifest_rejects_changed_inputs(self):
        path = self.folder / 'manifest.json'
        expected = {'purpose': 'fixture', 'api': 'unchanged'}
        sol.verify_or_save_manifest(self.ns, path, expected)
        sol.verify_or_save_manifest(self.ns, path, expected)
        with self.assertRaisesRegex(RuntimeError, 'Extension inputs/settings/client changed'):
            sol.verify_or_save_manifest(self.ns, path, {**expected, 'api': 'changed'})
        path.write_text('{}')
        with self.assertRaisesRegex(RuntimeError, 'Extension manifest checksum mismatch'):
            sol.verify_or_save_manifest(self.ns, path, expected)

    def test_final_run_needs_billing_verification_before_network_calls(self):
        self.ns['CFG']['prices'] = {**self.prices, 'verified_for_account': False}
        manifest = sol.manifest_for(self.protocol, self.pilot, self.provenance,
                                    {**self.prices, 'verified_for_account': False}, 'fixture')
        with patch.object(sol.requests, 'get') as get, patch.object(sol.requests, 'post') as post:
            with self.assertRaisesRegex(RuntimeError, 'Verify account billing rates'):
                sol.run(self.ns, self.folder, manifest, 'evaluate')
            get.assert_not_called()
            post.assert_not_called()

    def test_validation_case_order_and_original_inputs_are_preserved(self):
        self.assertEqual([r['sample_id'] for r in self.pilot], self.protocol['pilot']['cases']['ids'])
        self.assertFalse(set(self.protocol['case_order']) & {r['sample_id'] for r in self.pilot})
        self.assertEqual(self.protocol['case_order'], [r['sample_id'] for r in self.protocol['cases']])
        self.assertEqual(sol.load_study()[3], self.provenance)

    def pilot_manifest(self):
        return {'extension_id': 'fixture', 'api_profiles': sol.entries(self.protocol),
                'pilot_cases': self.pilot[:1], 'prices': self.prices}

    def test_transport_error_is_recorded_before_stopping_further_submissions(self):
        access = Mock(status_code=200)
        access.json.return_value = {'id': 'gpt-6.1-terra'}
        failed = sol.requests.Response()
        failed.status_code = 400
        failed._content = b'{"error":{"code":"constructed_failure"}}'
        self.ns['save_json'](self.folder / 'manifest.json', self.pilot_manifest())
        with patch.dict(sol.os.environ, {'OPENAI_API_KEY': 'fixture-not-a-real-key'}), \
                patch.object(sol.requests, 'get', return_value=access), \
                patch.object(sol.requests, 'post', return_value=failed) as post:
            with self.assertRaisesRegex(RuntimeError, 'transport error'):
                sol.run(self.ns, self.folder, self.pilot_manifest(), 'pilot')
        self.assertEqual(post.call_count, 1)
        rows = self.ns['read_jsonl'](self.folder / 'pilot/fixture/api__zs_enforced/responses.jsonl')
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['http_status'], 400)
        self.assertEqual(rows[0]['failure_category'], 'transport_failure')

    def test_mock_pilot_creates_separate_records_and_unapproved_review(self):
        access = Mock(status_code=200)
        access.json.return_value = {'id': 'gpt-6.1-terra'}
        response = Mock(headers={'x-request-id': 'fixture-request'})
        response.json.return_value = {
            'status': 'completed', 'model': 'gpt-6.1-terra',
            'output': [{'content': [{'type': 'output_text', 'text': '{"intent":"card_arrival"}'}]}],
            'usage': {'input_tokens': 20, 'output_tokens': 10}}
        manifest = self.pilot_manifest()
        self.ns['save_json'](self.folder / 'manifest.json', manifest)
        with patch.dict(sol.os.environ, {'OPENAI_API_KEY': 'fixture-not-a-real-key'}), \
                patch.object(sol.requests, 'get', return_value=access) as get, \
                patch.object(sol.requests, 'post', return_value=response) as post:
            sol.run(self.ns, self.folder, manifest, 'pilot')
        self.assertEqual(post.call_count, 3)
        self.assertEqual(get.call_args.args[0], 'https://api.openai.com/v1/models/gpt-6.1-terra')
        self.assertTrue(all(call.kwargs['json']['model'] == 'gpt-6.1-terra'
                            and call.kwargs['json']['reasoning'] == {'effort': 'low'}
                            for call in post.call_args_list))
        review = sol.read(self.folder / 'technical_review.json')
        self.assertEqual(set(review['profiles']), {e['key'] for e in manifest['api_profiles']})
        self.assertTrue(all(not any(p['checks'].values()) for p in review['profiles'].values()))
        self.assertEqual({p.name for p in (self.folder / 'pilot/fixture').iterdir()
                          if p.is_dir()}, {e['key'].replace(':', '__') for e in manifest['api_profiles']})

    def test_account_confirmation_can_follow_pilot_but_rates_stay_frozen(self):
        before = sol.manifest_for(self.protocol, self.pilot, self.provenance, self.prices, 'fixture')
        confirmed = {**self.prices, 'verified_for_account': True}
        self.assertEqual(before, sol.manifest_for(self.protocol, self.pilot, self.provenance,
                                                 confirmed, 'fixture'))
        changed = {**confirmed, 'input_per_million': 999}
        self.assertNotEqual(before, sol.manifest_for(self.protocol, self.pilot, self.provenance,
                                                    changed, 'fixture'))

    def test_only_request_model_differs_from_the_frozen_sol_transport(self):
        original = self.ns['FrozenAPIRuntime'](self.protocol['config']['api'], 'pilot')
        runtime = self.ns['APIRuntime'](sol.entries(self.protocol)[0]['settings'], 'pilot')
        for condition in sol.CONDITIONS:
            messages = self.ns['messages_for'](self.pilot[0]['text'], condition)
            expected = original.prepare(messages, condition)
            expected['body']['model'] = 'gpt-6.1-terra'
            self.assertEqual(runtime.prepare(messages, condition), expected)
        expected_settings = copy.deepcopy(self.protocol['config']['api'])
        expected_settings['model'] = 'gpt-6.1-terra'
        self.assertEqual(self.ns['CFG']['api'], expected_settings)

    def test_sol_pilot_review_is_not_accepted_for_terra(self):
        manifest = self.pilot_manifest()
        with self.assertRaisesRegex(RuntimeError, 'Sol review cannot be reused'):
            sol.verify_review(self.ns, self.folder, manifest)
        self.ns['save_json'](self.folder / 'manifest.json', manifest)
        source = sol.ROOT / 'runs/api_extension/banking77_main_v1_sol_v1/technical_review.json'
        self.ns['save_json'](self.folder / 'technical_review.json', sol.read(source))
        with self.assertRaisesRegex(RuntimeError, 'Pilot review is stale'):
            sol.verify_review(self.ns, self.folder, manifest)

    def test_cli_rejects_the_historical_sol_output_folder(self):
        with patch.object(sol.sys, 'argv', ['run_terra_api.py', 'check',
                                           '--extension-id', 'banking77_main_v1_sol_v1']):
            with self.assertRaisesRegex(RuntimeError, 'Terra-specific extension ID'):
                sol.main()

    def test_evaluation_hold_blocks_before_network_or_journal_writes(self):
        root = self.folder
        (root / 'config').mkdir()
        for name in ('terra_api_prices.json', 'terra_api_amendment.json'):
            (root / 'config' / name).write_bytes((sol.ROOT / 'config' / name).read_bytes())
        folder = root / 'runs/api_extension/banking77_main_v1_terra_low_v1'
        self.ns['save_json'](folder / 'execution_hold.json', {'hold': True})
        with patch.object(sol, 'ROOT', root), \
                patch.object(sol, 'load_study', return_value=(self.protocol, self.notebook,
                                                            self.pilot, self.provenance)), \
                patch.object(sol.sys, 'argv', ['run_terra_api.py', 'evaluate']), \
                patch.object(sol.requests, 'get') as get, patch.object(sol.requests, 'post') as post:
            with self.assertRaisesRegex(RuntimeError, 'Evaluation is on hold'):
                sol.main()
            get.assert_not_called()
            post.assert_not_called()
        self.assertFalse((folder / 'test').exists())
        self.assertFalse((folder / 'manifest.json').exists())


if __name__ == '__main__':
    unittest.main()
