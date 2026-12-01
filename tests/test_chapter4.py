"""Notebook orchestration: frozen-code identity, guarded inputs, weight download and skips; no models."""
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import chapter4
import frozen_source


class FrozenSourceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in (frozen_source.FROZEN, frozen_source.PROTOCOL, frozen_source.ARCHIVED_NOTEBOOK,
                     'runs/banking77_main_v1/protocol_hash.json'):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(frozen_source.ROOT / name, self.root / name)

    def test_py_file_reproduces_the_frozen_code_fingerprint(self):
        protocol, cells = frozen_source.verify(self.root)
        self.assertEqual(frozen_source.code_digest(cells), protocol['hashes'][frozen_source.CODE_KEY])
        self.assertEqual(len(cells), 13)

    def test_any_edit_to_the_frozen_code_is_refused(self):
        path = self.root / frozen_source.FROZEN
        path.write_text(path.read_text().replace('SEED, FALLBACK, INVALID = 42,', 'SEED, FALLBACK, INVALID = 43,'))
        with self.assertRaisesRegex(RuntimeError, 'no longer matches'):
            frozen_source.verify(self.root)

    def test_api_runners_differ_from_their_archived_copies_only_by_the_documented_edit(self):
        for runner, extension in (('run_terra_api.py', 'banking77_main_v1_terra_low_v1'),
                                  ('run_terra_high_api.py', 'banking77_main_v1_terra_high_v1'),
                                  ('run_sol_api.py', 'banking77_main_v1_sol_v1')):
            folder = frozen_source.ROOT / 'runs/api_extension' / extension
            expected = json.loads((folder / 'manifest.json').read_text())['runner_sha256']
            current = frozen_source.ROOT / 'scripts' / runner
            self.assertTrue(frozen_source.runner_matches(current, folder / 'archive' / runner, expected), runner)
            altered = self.root / runner
            altered.write_text(current.read_text() + '\n# any other change\n')
            self.assertFalse(frozen_source.runner_matches(altered, folder / 'archive' / runner, expected), runner)

    def test_guard_restores_rewritten_frozen_inputs(self):
        protocol = {'hashes': {'data/manifests/splits.json': 'x', frozen_source.CODE_KEY: 'y'}}
        target = self.root / 'data/manifests/splits.json'
        target.parent.mkdir(parents=True)
        target.write_text('frozen')
        changes = []
        with frozen_source.guard(self.root, protocol, changes):
            target.write_text('rewritten')
        self.assertEqual(target.read_text(), 'frozen')
        self.assertEqual(changes[0]['attempted'], 'rewritten')


class EncoderWeightTests(unittest.TestCase):
    """The notebook fetches only missing weight files, through the GitHub release restore."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'snapshot').mkdir()
        self.files = []
        for checkpoint in ('seed_13', 'seed_42'):
            data = checkpoint.encode() * 1000
            self.files.append({'path': f'models/encoder/{checkpoint}/model.safetensors', 'checkpoint': checkpoint,
                               'asset_name': f'deberta-v3-large-{checkpoint}.safetensors',
                               'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()})
        self.manifest = {'repository': 'owner/repo', 'release_tag': 'tag', 'files': self.files}
        (self.root / 'snapshot/encoder_weights.json').write_text(json.dumps(self.manifest))

    def test_only_missing_checkpoints_are_requested(self):
        present = self.root / self.files[0]['path']
        present.parent.mkdir(parents=True)
        present.write_bytes(b'seed_13' * 1000)
        with patch('scripts.restore_encoder_weights.restore') as restore:
            chapter4.ensure_encoder_weights(self.root)
        restore.assert_called_once_with(self.manifest, self.root, only=['seed_42'])

    def test_nothing_is_downloaded_when_all_are_present(self):
        for entry in self.files:
            path = self.root / entry['path']
            path.parent.mkdir(parents=True)
            path.write_bytes(entry['checkpoint'].encode() * 1000)
        with patch('scripts.restore_encoder_weights.restore') as restore:
            chapter4.ensure_encoder_weights(self.root)
        restore.assert_not_called()


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = chapter4.Study()

    def test_saved_results_are_reused_without_loading_models(self):
        with patch.object(chapter4.Study, '_local_context', side_effect=AssertionError('must not load')), \
                patch.object(chapter4.Study, '_paid_allowed', side_effect=AssertionError('must not call API')):
            self.study.main_evaluation()
            self.study.terra_high()

    def test_paid_calls_are_off_by_default(self):
        self.assertFalse(self.study.allow_paid)
        self.assertFalse(self.study._paid_allowed('fixture', 0.0))

    def test_reproduction_refuses_when_frozen_inputs_differ(self):
        weights = [n for n in self.study.protocol['hashes'] if n.endswith('model.safetensors')]
        if all((chapter4.ROOT / n).is_file() for n in weights):
            self.skipTest('encoder weights present; this check needs them absent')
        with tempfile.NamedTemporaryFile() as binary, patch.dict(os.environ, {'LLAMA_SERVER': binary.name}):
            with self.assertRaisesRegex(RuntimeError, 'model.safetensors'):
                self.study._reproduction_context({'hardware_snapshot': dict}, self.study.protocol, 'fixture', [])
        self.assertFalse((chapter4.ROOT / 'runs' / self.study.reproduction_phase / 'manifest.json').exists())

    def test_missing_servers_without_build_tools_skip_with_a_clear_message(self):
        from scripts import build_llama_server, restore_server_snapshot
        environment = {k: v for k, v in os.environ.items() if k != 'LLAMA_SERVER'}
        with patch.dict(os.environ, environment, clear=True), \
                patch.object(build_llama_server, 'missing_builds', return_value=['llama.cpp']), \
                patch.object(restore_server_snapshot, 'parts_present', return_value=False), \
                patch.object(build_llama_server, 'build',
                             side_effect=build_llama_server.BuildUnavailable('Missing here: Linux')):
            with self.assertRaisesRegex(chapter4.Skip, 'Missing here: Linux'):
                self.study._reproduction_context({'hardware_snapshot': dict}, self.study.protocol, 'fixture', [])

    def test_missing_servers_are_built_and_recorded_when_the_archive_is_absent(self):
        from scripts import build_llama_server, restore_server_snapshot
        weights = [n for n in self.study.protocol['hashes'] if n.endswith('model.safetensors')]
        if not all((chapter4.ROOT / n).is_file() for n in weights):
            self.skipTest('needs the encoder weights present to reach the reproduction record')
        record = {'revision': '7049ff0', 'llama_server_sha256': 'f' * 64}
        saved = {}

        class Stop(Exception):
            pass

        def capture(path, manifest):
            saved.update(manifest)
            raise Stop

        environment = {k: v for k, v in os.environ.items() if k != 'LLAMA_SERVER'}
        with patch.dict(os.environ, environment, clear=True), \
                patch.object(build_llama_server, 'missing_builds', return_value=['llama.cpp']), \
                patch.object(restore_server_snapshot, 'parts_present', return_value=False), \
                patch.object(build_llama_server, 'build', return_value=[record]) as build, \
                patch.object(chapter4.syn, 'verify_or_save_manifest', side_effect=capture):
            with self.assertRaises(Stop):
                self.study._reproduction_context({'hardware_snapshot': dict}, self.study.protocol, 'fixture', [])
        build.assert_called_once()
        self.assertIn('llama_server_source_builds', saved['deviations'])

    def test_reproduction_manifest_is_identical_across_sessions(self):
        """An interrupted reproduction must be able to resume: telemetry may not enter the compared manifest."""
        weights = [n for n in self.study.protocol['hashes'] if n.endswith('model.safetensors')]
        if not all((chapter4.ROOT / n).is_file() for n in weights):
            self.skipTest('needs the encoder weights present to reach the reproduction record')
        manifests, readings = [], iter(['GPU 41C 120W 3815MiB', 'GPU 63C 240W 44535MiB'])

        class Stop(Exception):
            pass

        def capture(path, manifest):
            manifests.append(manifest)
            raise Stop

        def snapshot():
            return {'host': 'fixture', 'nvidia_smi': next(readings)}

        with tempfile.NamedTemporaryFile() as binary, patch.dict(os.environ, {'LLAMA_SERVER': binary.name}), \
                patch.object(chapter4.syn, 'verify_or_save_manifest', side_effect=capture), \
                patch.object(chapter4, 'gpu_inventory', return_value=['Quadro RTX 8000, 610.57.04']):
            for _ in range(2):
                with self.assertRaises(Stop):
                    self.study._reproduction_context({'hardware_snapshot': snapshot}, self.study.protocol, 'fixture', [])
        self.assertEqual(manifests[0], manifests[1])
        self.assertNotIn('nvidia_smi', manifests[0]['deviations']['hardware'])
        self.assertEqual(manifests[0]['deviations']['hardware']['gpus'], ['Quadro RTX 8000, 610.57.04'])

    def test_reproduction_writes_original_logs_into_its_own_folder(self):
        weights = [n for n in self.study.protocol['hashes'] if n.endswith('model.safetensors')]
        if not all((chapter4.ROOT / n).is_file() for n in weights):
            self.skipTest('needs the encoder weights present to reach the reproduction record')
        written = []
        ns = {'hardware_snapshot': dict, 'append_jsonl': lambda path, row: written.append(Path(path))}
        folder = chapter4.ROOT / 'runs' / self.study.reproduction_phase
        created = [p for p in (chapter4.ROOT / 'runs/reproduction', folder) if not p.exists()]
        self.addCleanup(lambda: created and shutil.rmtree(created[0], ignore_errors=True))
        with tempfile.NamedTemporaryFile() as binary, patch.dict(os.environ, {'LLAMA_SERVER': binary.name}), \
                patch.object(chapter4.syn, 'verify_or_save_manifest'), \
                patch.object(chapter4, 'gpu_inventory', return_value=[]):
            self.study._prepare_log = ''
            self.study._reproduction_context(ns, self.study.protocol, 'fixture', [])
        ns['append_jsonl'](chapter4.ROOT / 'runs/cache/events.jsonl', {})
        ns['append_jsonl'](folder / 'journal.jsonl', {})
        self.assertEqual(written[0], (folder / 'redirected/cache/events.jsonl').resolve())
        self.assertEqual(written[1], (folder / 'journal.jsonl').resolve())

    def test_unusable_llama_server_override_is_dropped(self):
        with patch.dict(os.environ, {'LLAMA_SERVER': 'llama-server-that-does-not-exist'}), \
                patch.object(chapter4, 'say'):
            chapter4.check_llama_server_override()
            self.assertNotIn('LLAMA_SERVER', os.environ)
        with tempfile.NamedTemporaryFile() as binary, patch.dict(os.environ, {'LLAMA_SERVER': binary.name}), \
                patch.object(chapter4, 'say'):
            chapter4.check_llama_server_override()
            self.assertEqual(os.environ['LLAMA_SERVER'], binary.name)

    def test_env_example_sets_no_llama_server(self):
        lines = (chapter4.ROOT / '.env.example').read_text().splitlines()
        self.assertFalse([line for line in lines if line.startswith(('LLAMA_SERVER', 'HF_TOKEN'))])

    def test_package_comparison_reads_local_builds(self):
        packages = chapter4.installed_packages('Babel==2.11.0\nnumpy @ file:///croot/numpy_1/work\n# note\n')
        self.assertEqual(packages, {'babel': '2.11.0', 'numpy': 'local build'})


class ChangedAfterArchiveTests(unittest.TestCase):
    """Re-run audits accept committed edits made after a run was archived, and nothing earlier."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.git('init', '-q')
        self.write('prior.txt', 'before the run')
        self.expected = {'prior.txt': hashlib.sha256(b'before the run').hexdigest()}
        self.record = self.root / 'run/evaluation_completion.json'

    def git(self, *args):
        subprocess.run(['git', '-C', str(self.root), '-c', 'user.name=t', '-c', 'user.email=t@t', *args],
                       check=True, capture_output=True)

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def commit(self, *names):
        self.git('add', *names)
        self.git('commit', '-q', '-m', 'step')

    def test_edit_after_archive_is_disclosed(self):
        self.write('run/evaluation_completion.json', '{}')
        self.commit('prior.txt', 'run/evaluation_completion.json')
        self.assertEqual(frozen_source.changed_after_archive(self.root, self.expected, self.record), [])
        self.write('prior.txt', 'edited later')
        self.commit('prior.txt')
        self.assertEqual(frozen_source.changed_after_archive(self.root, self.expected, self.record), ['prior.txt'])

    def test_change_before_archive_fails(self):
        self.write('prior.txt', 'changed during the run')
        self.write('run/evaluation_completion.json', '{}')
        self.commit('prior.txt', 'run/evaluation_completion.json')
        with self.assertRaisesRegex(RuntimeError, 'already differed'):
            frozen_source.changed_after_archive(self.root, self.expected, self.record)

    def record_edit(self, after_text):
        self.write(frozen_source.POST_ARCHIVE_RECORD, json.dumps({'records': {'run/evaluation_completion.json': {
            'archived_in_commit': 'abc', 'files': {'prior.txt': {
                'sha256_at_run': self.expected['prior.txt'],
                'sha256_after_edit': hashlib.sha256(after_text.encode()).hexdigest()}}}}}))

    def fresh_copy_with_later_edit(self):
        """A fresh history: one commit that already contains the later edit."""
        self.write('prior.txt', 'edited later')
        self.write('run/evaluation_completion.json', '{}')
        self.commit('prior.txt', 'run/evaluation_completion.json')

    def test_fresh_history_without_record_fails(self):
        self.fresh_copy_with_later_edit()
        with self.assertRaisesRegex(RuntimeError, 'already differed'):
            frozen_source.changed_after_archive(self.root, self.expected, self.record)

    def test_fresh_history_accepts_recorded_edit(self):
        self.fresh_copy_with_later_edit()
        self.record_edit('edited later')
        self.assertEqual(frozen_source.changed_after_archive(self.root, self.expected, self.record), ['prior.txt'])

    def test_fresh_history_rejects_edit_not_in_record(self):
        self.fresh_copy_with_later_edit()
        self.record_edit('a different later edit')
        with self.assertRaisesRegex(RuntimeError, 'already differed'):
            frozen_source.changed_after_archive(self.root, self.expected, self.record)

    def test_no_git_at_all_accepts_recorded_edit(self):
        self.write('prior.txt', 'edited later')
        self.record_edit('edited later')
        shutil.rmtree(self.root / '.git')
        self.assertEqual(frozen_source.changed_after_archive(self.root, self.expected, self.record), ['prior.txt'])


if __name__ == '__main__':
    unittest.main()
