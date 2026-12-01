import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import build_llama_server as builder  # noqa: E402
from scripts import restore_server_snapshot as snapshot  # noqa: E402


class BuildLlamaServerTests(unittest.TestCase):
    """Both frozen llama.cpp servers are rebuilt from the pinned source, the GPT-OSS one with its patch."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'config/backend_patches').mkdir(parents=True)
        (self.root / builder.PATCH).write_text('patch')
        (self.root / 'config/local.json').write_text(json.dumps({'local_models': [
            {'backend': 'llama.cpp', 'backend_revision': 'abc123'},
            {'backend': 'llama.cpp', 'backend_revision': 'abc123 + parser patch SHA256 x'},
            {'backend': 'transformers'}]}))
        self.commands = []

    def fake_run(self, command, cwd=None, **kwargs):
        self.commands.append((Path(cwd).name if cwd else None, list(map(str, command))))
        if command[:2] == ['git', 'rev-parse']:
            return subprocess.CompletedProcess(command, 0, stdout='abc123\n')
        if command[:1] == ['nvidia-smi']:
            return subprocess.CompletedProcess(command, 0, stdout='7.5\n')
        if command[:2] == ['cmake', '--build']:
            binary = Path(cwd) / 'build/bin/llama-server'
            binary.parent.mkdir(parents=True)
            binary.write_bytes(b'server')
        return subprocess.CompletedProcess(command, 0, stdout='')

    def build_tools(self):
        return [patch.object(builder.platform, 'system', return_value='Linux'),
                patch.object(builder.shutil, 'which', side_effect=lambda tool: f'/usr/bin/{tool}'),
                patch.object(builder.subprocess, 'run', side_effect=self.fake_run)]

    def test_builds_both_servers_and_patches_only_the_gptoss_one(self):
        patches = self.build_tools()
        for p in patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in patches])
        records = builder.build(self.root, say=lambda message: None)
        self.assertEqual([r['patch'] for r in records], [None, builder.PATCH])
        applied = {folder for folder, command in self.commands if command[:2] == ['git', 'apply']}
        self.assertEqual(applied, {'llama.cpp-diagnostics'})
        configure = [command for _, command in self.commands if command[:2] == ['cmake', '-B']][0]
        self.assertIn('-DCMAKE_CUDA_ARCHITECTURES=75', configure)
        self.assertIn('-DGGML_CUDA=ON', configure)
        fetched = [command for _, command in self.commands if command[:2] == ['git', 'fetch']]
        self.assertTrue(all(command[-1] == 'abc123' for command in fetched))
        for name in builder.BUILDS:
            self.assertTrue(builder.server_path(self.root, name).is_file())
            self.assertTrue((self.root / '.runtime' / name / 'source_build.json').is_file())
        self.assertEqual(builder.missing_builds(self.root), [])

    def test_existing_servers_are_not_rebuilt(self):
        for name in builder.BUILDS:
            path = builder.server_path(self.root, name)
            path.parent.mkdir(parents=True)
            path.write_bytes(b'server')
        with patch.object(builder.subprocess, 'run', side_effect=AssertionError('must not build')):
            self.assertEqual(builder.build(self.root), [])

    def test_a_machine_without_build_tools_gets_a_clear_message(self):
        with patch.object(builder.platform, 'system', return_value='Darwin'), \
                patch.object(builder.shutil, 'which', return_value=None), \
                patch.object(builder, 'nvcc', return_value=None):
            with self.assertRaisesRegex(builder.BuildUnavailable, 'Missing here: Linux.*nvidia-smi.*nvcc.*cmake'):
                builder.build(self.root)

    def test_a_partial_folder_is_not_overwritten(self):
        partial = self.root / '.runtime/llama.cpp'
        partial.mkdir(parents=True)
        (partial / 'leftover').write_text('x')
        patches = self.build_tools()
        for p in patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in patches])
        with self.assertRaisesRegex(builder.BuildUnavailable, 'Remove that folder'):
            builder.build(self.root, ['llama.cpp'], say=lambda message: None)


class SnapshotPartsTests(unittest.TestCase):
    def test_missing_archive_parts_are_explained(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'snapshot').mkdir()
            (root / 'snapshot/backends.json').write_text(json.dumps(
                {'root': '.runtime', 'parts': [{'path': 'snapshot/backends.tar.zst.part0001', 'bytes': 1, 'sha256': 'x'}]}))
            with patch.object(snapshot, 'ROOT', root):
                self.assertFalse(snapshot.parts_present('backends'))
                with self.assertRaisesRegex(FileNotFoundError, 'build llama.cpp from source'):
                    snapshot.verify_parts('backends')


if __name__ == '__main__':
    unittest.main()
