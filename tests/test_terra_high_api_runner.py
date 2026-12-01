"""High-extension isolation and authorization checks; all network is mocked."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from scripts import run_terra_api as low
from scripts import run_terra_high_api as high


class TerraHighRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol, cls.notebook, cls.pilot, cls.provenance = high.load_study()
        cls.prices = high.read(high.ROOT / 'config/terra_api_prices.json')

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def test_only_effort_changes_in_requests_for_every_condition(self):
        original = copy.deepcopy(self.protocol)
        client = {'scope': 'offline fixture'}
        a = low.namespace(self.protocol, self.notebook, self.folder, self.prices, client)
        b = high.namespace(self.protocol, self.notebook, self.folder, self.prices, client)
        api_a = a['APIRuntime'](low.entries(self.protocol)[0]['settings'], 'test')
        api_b = b['APIRuntime'](high.entries(self.protocol)[0]['settings'], 'test')
        for condition in high.CONDITIONS:
            for case in (self.pilot[0], self.protocol['cases'][0], self.protocol['cases'][-1]):
                messages = a['messages_for'](case['text'], condition)
                expected = api_a.prepare(messages, condition)
                expected['body']['reasoning']['effort'] = 'high'
                self.assertEqual(api_b.prepare(messages, condition), expected)
        self.assertEqual(self.protocol, original)
        self.assertEqual(low.REASONING_EFFORT, 'low')
        self.assertNotIn('LocalRuntime', b)
        self.assertNotIn('EncoderRuntime', b)

    def test_pilot_and_evaluation_hold_block_before_network_or_writes(self):
        for stage in ('pilot', 'evaluate'):
            with patch.object(high, 'ROOT', self.folder), \
                    patch.object(high.sys, 'argv', ['run_terra_high_api.py', stage]), \
                    patch.object(high, 'load_study') as load, \
                    patch.object(high.requests, 'get') as get, patch.object(high.requests, 'post') as post:
                with self.assertRaisesRegex(RuntimeError, 'on hold'):
                    high.main()
                load.assert_not_called()
                get.assert_not_called()
                post.assert_not_called()
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_false_hold_alone_is_not_an_authorization(self):
        path = self.folder / 'execution_hold.json'
        for state in ({'hold': False}, {'hold': False, 'authorized_stages': ['pilot']}):
            path.write_text(json.dumps(state))
            with self.assertRaisesRegex(RuntimeError, 'on hold'):
                high.require_execution_permission(self.folder, 'pilot')
        path.write_text(json.dumps({'hold': False, 'authorized_stages': ['pilot'],
                                    'direct_user_authorization': 'constructed fixture, not a real release'}))
        high.require_execution_permission(self.folder, 'pilot')
        with self.assertRaisesRegex(RuntimeError, 'on hold'):
            high.require_execution_permission(self.folder, 'evaluate')

    def test_historical_output_ids_are_rejected(self):
        for identifier in ('banking77_main_v1_terra_low_v1', 'banking77_main_v1_sol_v1', '../unsafe'):
            with patch.object(high.sys, 'argv', ['run_terra_high_api.py', 'check', '--extension-id', identifier]):
                with self.assertRaises(RuntimeError):
                    high.main()

    def test_direct_run_cannot_bypass_the_hold(self):
        for stage in ('pilot', 'evaluate'):
            with patch.object(high.requests, 'get') as get, patch.object(high.requests, 'post') as post:
                with self.assertRaisesRegex(RuntimeError, 'on hold'):
                    high.run({}, self.folder, {}, stage)
                get.assert_not_called()
                post.assert_not_called()

    def test_held_extension_cannot_reuse_low_technical_review(self):
        ns = high.namespace(self.protocol, self.notebook, self.folder, self.prices, {'scope': 'fixture'})
        manifest = high.manifest_for(self.protocol, self.pilot, self.provenance, self.prices, 'fixture')
        ns['save_json'](self.folder / 'manifest.json', manifest)
        low_review = high.ROOT / 'runs/api_extension/banking77_main_v1_terra_low_v1/technical_review.json'
        ns['save_json'](self.folder / 'technical_review.json', high.read(low_review))
        with self.assertRaisesRegex(RuntimeError, 'Pilot review is stale'):
            high.verify_review(ns, self.folder, manifest)

    def test_mock_pilot_records_high_and_preserves_first_attempts(self):
        ns = high.namespace(self.protocol, self.notebook, self.folder, self.prices, {'scope': 'fixture'})
        manifest = {'extension_id': 'fixture', 'api_profiles': high.entries(self.protocol),
                    'pilot_cases': self.pilot[:1], 'prices': self.prices}
        ns['save_json'](self.folder / 'manifest.json', manifest)
        ns['save_json'](self.folder / 'execution_hold.json', {
            'hold': False, 'authorized_stages': ['pilot'],
            'direct_user_authorization': 'constructed fixture, not a real release'})
        access = Mock(status_code=200)
        access.json.return_value = {'id': high.MODEL}
        response = Mock(headers={'x-request-id': 'fixture-request'})
        response.json.return_value = {'status': 'completed', 'model': high.MODEL,
            'output': [{'content': [{'type': 'output_text', 'text': '{"intent":"card_arrival"}'}]}],
            'usage': {'input_tokens': 20, 'output_tokens': 10}}
        with patch.dict(high.os.environ, {'OPENAI_API_KEY': 'fixture-not-a-real-key'}), \
                patch.object(high.requests, 'get', return_value=access), \
                patch.object(high.requests, 'post', return_value=response) as post:
            high.run(ns, self.folder, manifest, 'pilot')
            self.assertEqual(post.call_count, 3)
            high.run(ns, self.folder, manifest, 'pilot')
            self.assertEqual(post.call_count, 3)
            for call in post.call_args_list:
                self.assertEqual(call.kwargs['json']['reasoning'], {'effort': 'high'})
                self.assertEqual(call.kwargs['json']['max_output_tokens'], 4096)
        review = high.read(self.folder / 'technical_review.json')
        self.assertTrue(all(not any(p['checks'].values()) for p in review['profiles'].values()))


if __name__ == '__main__':
    unittest.main()
