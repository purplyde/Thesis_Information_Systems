"""Audit saved pilot evidence offline; mutations are confined to temporary copies."""
import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import review_terra_pilot as audit


class TerraPilotReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        source = audit.runner.ROOT / 'runs/api_extension/banking77_main_v1_terra_low_v1'
        self.folder = Path(self.temp.name) / 'pilot_copy'
        shutil.copytree(source, self.folder)
        self.responses = next(self.folder.glob('pilot/*/api__zs_enforced/responses.jsonl'))

    def test_review_reproduces_without_api_calls(self):
        with patch.object(audit.runner.requests, 'get') as get, \
                patch.object(audit.runner.requests, 'post') as post, \
                contextlib.redirect_stdout(io.StringIO()):
            audit.review_pilot(self.folder)
        get.assert_not_called()
        post.assert_not_called()
        evidence = audit.runner.read(self.folder / 'technical_review_evidence.json')
        self.assertTrue(evidence['technical_review_passed'])
        self.assertEqual(sum(p['n'] for p in evidence['profiles'].values()), 60)
        self.assertAlmostEqual(evidence['known_cost_usd_before_tax'], .0209974)

    def test_changed_model_request_is_rejected(self):
        rows = [json.loads(line) for line in self.responses.read_text().splitlines()]
        rows[0]['request']['body']['model'] = 'constructed_wrong_model'
        self.responses.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        with self.assertRaisesRegex(RuntimeError, 'Frozen request mismatch'):
            audit.review_pilot(self.folder)

    def test_downloaded_weights_match_a_run_saved_without_them(self):
        saved = audit.runner.read(self.folder / 'manifest.json')['provenance']
        weight = next(iter(saved['unused_missing_encoder_inputs']))
        current = {**saved, 'verified_parent_inputs': {**saved['verified_parent_inputs'], weight: 'f' * 64},
                   'unused_missing_encoder_inputs': {k: v for k, v in saved['unused_missing_encoder_inputs'].items() if k != weight}}
        self.assertEqual(audit.runner.frozen_source.as_saved(current, saved), saved)
        changed = {**current, 'verified_parent_inputs': {**current['verified_parent_inputs'], 'config/oos_codebook.md': '0' * 64}}
        self.assertNotEqual(audit.runner.frozen_source.as_saved(changed, saved), saved)

    def test_missing_terminal_record_is_rejected(self):
        lines = self.responses.read_text().splitlines()
        self.responses.write_text('\n'.join(lines[:-1]) + '\n')
        with self.assertRaisesRegex(RuntimeError, 'Incomplete/changed pilot'):
            audit.review_pilot(self.folder)


if __name__ == '__main__':
    unittest.main()
