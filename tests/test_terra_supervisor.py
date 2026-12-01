"""Recovery policy checks never launch workers or send requests."""
import unittest
from scripts import supervise_terra_evaluation as s


class TerraSupervisorTests(unittest.TestCase):
    def snapshot(self, completed, case, code=503):
        return {'provider_completed': completed,
                'latest_failure': {'profile': 'api:five_enforced', 'sample_id': case, 'http_status': code}}

    def test_new_503_after_success_uses_initial_wait(self):
        result = s.recovery_decision(self.snapshot(10, 'old'), self.snapshot(20, 'new'), 1, 2)
        self.assertTrue(result['continue'])
        self.assertEqual(result['delay_s'], 60)
        self.assertEqual(result['streak'], 1)

    def test_backoff_and_stop_when_no_requests_succeed(self):
        first = self.snapshot(10, 'first')
        second = self.snapshot(10, 'second')
        result = s.recovery_decision(first, second, 1, 1)
        self.assertEqual(result['delay_s'], 120)
        result = s.recovery_decision(second, self.snapshot(10, 'third'), 2, 2)
        self.assertFalse(result['continue'])

    def test_auth_rate_limit_and_other_http_errors_stop(self):
        for code in (400, 401, 403, 429, 500):
            result = s.recovery_decision(self.snapshot(10, 'old'), self.snapshot(11, 'new', code), 1, 1)
            self.assertFalse(result['continue'])

    def test_no_fresh_503_does_not_trigger_a_restart(self):
        before = self.snapshot(10, 'old')
        self.assertFalse(s.recovery_decision(before, before, 1, 1)['continue'])

    def test_total_recovery_launch_limit(self):
        result = s.recovery_decision(self.snapshot(10, 'old'), self.snapshot(100, 'new'), s.MAX_LAUNCHES, 1)
        self.assertFalse(result['continue'])

    def test_confirmed_500_server_error_allows_recovery(self):
        after = self.snapshot(20, 'server_error_case', 500)
        after['latest_failure']['payload'] = {'error': {'type': 'server_error', 'code': None}}
        decision = s.recovery_decision(self.snapshot(10, 'old'), after, 1, 1)
        self.assertTrue(decision['continue'])
        self.assertEqual(decision['delay_s'], 60)

    def test_unrecognized_500_body_does_not_allow_recovery(self):
        for payload in (None, {'body': 'unknown'}, {'error': 'unknown'},
                        {'error': {'type': 'invalid_request_error'}}):
            after = self.snapshot(20, 'new', 500)
            after['latest_failure']['payload'] = payload
            self.assertFalse(s.recovery_decision(self.snapshot(10, 'old'), after, 1, 1)['continue'])

    def test_mixed_transient_errors_keep_the_consecutive_stop_limit(self):
        before = self.snapshot(10, 'first', 503)
        after = self.snapshot(10, 'second', 500)
        after['latest_failure']['payload'] = {'error': {'type': 'server_error'}}
        self.assertEqual(s.recovery_decision(before, after, 1, 1)['delay_s'], 120)
        self.assertFalse(s.recovery_decision(after, self.snapshot(10, 'third'), 2, 2)['continue'])


if __name__ == '__main__':
    unittest.main()
