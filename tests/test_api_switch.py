"""Scheduling checks load notebook definitions without data downloads or inference."""
import ast
import copy
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import nbformat
import pandas as pd

import frozen_source

# Frozen notebook copy used as a protocol_inputs() fixture; definitions come from chapter4_frozen.py.
NOTEBOOK = frozen_source.ROOT / frozen_source.ARCHIVED_NOTEBOOK
DEFINITIONS = {
    'APIRuntime', 'execution_enabled', 'require_pilot_review', 'make_runtime',
    'run_condition', 'run_pilot', 'evaluate_all', 'collect_complete',
    'freeze_protocol', 'protocol_inputs', 'sha_file', 'canonical', 'digest',
    'save_json', 'load_json', 'now',
}


def notebook_namespace():
    from datetime import datetime, timezone
    ns = {'Path': Path, 'json': json, 'pd': pd, 're': re, 'hashlib': hashlib,
          'shutil': shutil, 'subprocess': subprocess, 'sys': sys, 'datetime': datetime,
          'timezone': timezone, 'RUN_GPT_6_1_SOL': False}
    for source in frozen_source.cells():
        for node in ast.parse(source).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in DEFINITIONS:
                exec(compile(ast.Module(body=[node], type_ignores=[]), frozen_source.FROZEN, 'exec'), ns)
    return ns


class ApiSwitchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.ns = notebook_namespace()
        self.cfg = {'study_id': 'fixture', 'pilot_cycle': 'initial',
                    'pilot_corrections': [], 'definitions_reviewed': True,
                    'api': {'status': 'executable'}, 'hardware': {}}
        self.entries = [self.entry('phi4', 'zs_enforced')]
        self.entries += [self.entry('api', c) for c in ('zs_enforced', 'five_enforced', 'zs_prompt_only')]
        self.cases = pd.DataFrame([{'sample_id': 'fixture_case'}])
        self.protocol = {'study_id': 'fixture', 'profiles': self.entries,
                         'cases': self.cases.to_dict('records'), 'case_order': ['fixture_case']}
        self.ns.update(CFG=self.cfg, ROOT=self.root, RUNS=self.root / 'runs',
                       PILOT_CASES=self.cases, PILOT_MANIFEST={'ids': ['fixture_case']},
                       FINAL_ANNOTATIONS=True, VALIDATOR_CHECKS_PASSED=True,
                       profiles=lambda: self.entries, profile_fingerprint=lambda e: e['key'],
                       verify_frozen=lambda: self.protocol, read_jsonl=lambda path: [])
        self.runtimes = []
        self.calls = []

        def make_runtime(entry, phase):
            runtime = Mock()
            self.runtimes.append(entry['model_id'])
            return runtime

        def run_condition(runtime, entry, cases, phase, run_id):
            self.calls.append(entry['key'])
            return cases.to_dict('records')

        self.ns.update(make_runtime=make_runtime, run_condition=run_condition)

    @staticmethod
    def entry(model, condition):
        return {'key': f'{model}:{condition}', 'model_id': model, 'condition': condition,
                'status': 'executable', 'reason': '', 'supported': True, 'settings': {}}

    def review(self, entries):
        fields = ['load_and_memory', 'full_prompt_delivery', 'enforcement_support',
                  'termination', 'logging', 'token_accounting']
        return {'profiles': {e['key']: {'fingerprint': e['key'], 'checks': dict.fromkeys(fields, True),
                                       'reviewer_note': 'Constructed verification only'} for e in entries}}

    def test_default_and_direct_api_guards(self):
        initial = next(c.source for c in nbformat.read(NOTEBOOK, 4).cells
                       if c.cell_type == 'code' and 'STAGE = ' in c.source)
        self.assertIn('RUN_GPT_6_1_SOL = False', initial)
        requests = Mock()
        self.ns.update(requests=requests)
        runtime = self.ns['APIRuntime']({}, 'pilot')
        with self.assertRaisesRegex(RuntimeError, 'disabled'):
            runtime.start()
        with self.assertRaisesRegex(RuntimeError, 'disabled'):
            runtime.submit({})
        requests.post.assert_not_called()
        self.assertTrue(self.ns['execution_enabled'](self.entries[0]))
        self.assertFalse(self.ns['execution_enabled'](self.entries[1]))

    def test_pilot_off_preserves_existing_api_review_then_on_schedules_api(self):
        path = self.ns['RUNS'] / 'pilot/technical_review_initial.json'
        old_review = self.review(self.entries[1:])
        self.ns['save_json'](path, old_review)
        self.ns['run_pilot']()
        self.assertEqual(self.calls, ['phi4:zs_enforced'])
        saved = self.ns['load_json'](path)
        self.assertEqual(saved['profiles']['api:zs_enforced'], old_review['profiles']['api:zs_enforced'])
        self.ns['RUN_GPT_6_1_SOL'] = True
        self.calls.clear()
        self.ns['run_pilot']()
        self.assertEqual(self.calls, [e['key'] for e in self.entries])

    def test_evaluation_toggle_and_saved_request_reuse(self):
        self.ns['evaluate_all']()
        self.assertEqual(self.calls, ['phi4:zs_enforced'])
        self.assertNotIn('api', self.runtimes)
        self.ns['RUN_GPT_6_1_SOL'] = True
        self.ns['read_jsonl'] = lambda path: [{'sample_id': 'fixture_case'}] if 'phi4__' in str(path) else []
        self.calls.clear()
        self.ns['evaluate_all']()
        self.assertEqual(self.calls, [e['key'] for e in self.entries[1:]])
        self.ns['read_jsonl'] = lambda path: [{'sample_id': 'fixture_case'}]
        self.calls.clear()
        self.ns['evaluate_all']()
        self.assertEqual(self.calls, [])

    def test_deferred_api_requires_review_before_first_api_evaluation(self):
        self.protocol['api_pilot_deferred_at_freeze'] = [e['key'] for e in self.entries[1:]]
        self.ns['RUN_GPT_6_1_SOL'] = True
        path = self.ns['RUNS'] / 'pilot/technical_review_initial.json'
        self.ns['save_json'](path, self.review(self.entries[:1]))
        with self.assertRaisesRegex(AssertionError, 'api:zs_enforced'):
            self.ns['evaluate_all']()
        self.assertEqual(self.calls, [])
        self.ns['save_json'](path, self.review(self.entries))
        self.ns['evaluate_all']()
        self.assertEqual(len(self.calls), 4)

    def test_coverage_discloses_skip_and_keeps_saved_api_results(self):
        exported = []
        self.ns['table'] = lambda frame, name: exported.append(frame)
        records, coverage = self.ns['collect_complete'](self.protocol)
        api = coverage[coverage.model_id == 'api']
        self.assertTrue(api.reason.str.startswith('skipped:').all())
        self.assertFalse(api.execution_enabled.any())
        row = {'sample_id': 'fixture_case', 'valid_response': True, 'success': True, 'rejected': False}
        self.ns['read_jsonl'] = lambda path: [row] if 'api__' in str(path) else []
        records, coverage = self.ns['collect_complete'](self.protocol)
        self.assertEqual(set(records), {e['key'] for e in self.entries[1:]})
        self.assertTrue(coverage[coverage.model_id == 'api'].complete.all())

    def test_local_freeze_defers_api_pilot_without_removing_roster(self):
        self.cases = pd.DataFrame([{'sample_id': 'fixture_case', 'reference': 'fixture_label',
                                    'domain': float('nan')}])
        cfg = json.loads((frozen_source.ROOT / 'config/local.example.json').read_text())
        cfg['api']['status'] = 'executable'
        cfg['definitions_reviewed'] = True
        cfg['definition_review_note'] = 'Verification fixture'
        cfg['hardware']['allocation_verified'] = True
        cfg['prices']['verified_for_account'] = True
        cfg['study_id'] = 'fixture'
        cfg['scenarios'] = []
        local = cfg['local_models'][0]
        local.update(status='executable', backend='endpoint', cancel_path='/cancel',
                     termination_verified=True, grammar_artifact='schema.json')
        for key in ('upstream_revision', 'backend_revision', 'tokenizer_revision',
                    'chat_template_revision', 'precision', 'reasoning_mode', 'conversion_notes'):
            local[key] = 'verification fixture'
        cfg['local_models'] = [local]
        (self.root / 'schema.json').write_text('{}')
        shutil.copy2(NOTEBOOK, self.root / NOTEBOOK.name)
        for name in ('first_pass.csv', 'final_annotations.csv', 'annotation_provenance.json'):
            path = self.root / 'data/annotation' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('verification fixture')
        self.ns.update(CFG=cfg, DATA=self.root / 'data', FINAL_CASES=self.cases,
                       CASE_ORDER=['fixture_case'], SPLIT_MANIFEST={}, PROMPT_MANIFEST={}, PRIMARY_PAIRS=[],
                       protocol_inputs=lambda: {'code': 'verification fixture'}, hardware_snapshot=lambda: {})
        review_path = self.ns['RUNS'] / 'pilot/technical_review_initial.json'
        self.ns['save_json'](review_path, self.review(self.entries[:1]))
        with patch.object(subprocess, 'check_output', return_value='fixture==1\n'):
            frozen = self.ns['freeze_protocol']()
        self.assertEqual(frozen['profiles'], self.entries)
        self.assertEqual(frozen['cases'], [{'sample_id': 'fixture_case',
                                          'reference': 'fixture_label', 'domain': None}])
        json.dumps(frozen, allow_nan=False)
        self.assertEqual(frozen['api_pilot_deferred_at_freeze'], [e['key'] for e in self.entries[1:]])
        self.ns['RUN_GPT_6_1_SOL'] = True
        with self.assertRaisesRegex(AssertionError, 'api:zs_enforced'):
            self.ns['freeze_protocol']()

    def test_switch_can_change_without_changing_frozen_code_hash(self):
        data = self.root / 'data'
        self.ns.update(DATA=data)
        self.cfg['local_models'] = []
        shutil.copy2(NOTEBOOK, self.root / NOTEBOOK.name)
        for path in ['requirements.txt', 'config/intent_definitions.json', 'config/oos_codebook.md',
                     'data/annotation/first_pass.csv', 'data/annotation/final_annotations.csv',
                     'data/annotation/annotation_provenance.json', 'data/manifests/splits.json', 'data/manifests/prompts.json']:
            destination = self.root / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text('verification fixture')
        before = self.ns['protocol_inputs']()['empirical_chapter4.ipynb:code']
        local = self.root / NOTEBOOK.name
        nb = nbformat.read(local, 4)
        for cell in nb.cells:
            if cell.cell_type == 'code':
                cell.source = re.sub(r'^RUN_GPT_6_1_SOL = False$', 'RUN_GPT_6_1_SOL = True', cell.source, flags=re.MULTILINE)
        nbformat.write(nb, local)
        self.assertEqual(before, self.ns['protocol_inputs']()['empirical_chapter4.ipynb:code'])


if __name__ == '__main__':
    unittest.main()
