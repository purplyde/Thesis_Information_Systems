"""Exercise bounded artifact acquisition without model downloads or inference."""
import ast
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import requests

import frozen_source


class ArtifactCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.profile = {'id': 'current', 'artifact': {'repo': 'fixture/current', 'revision': 'fixed', 'files': ['model.gguf']},
                        'artifact_local_paths': {'model.gguf': str(self.root / 'current/model.gguf')},
                        'artifact_expected_sha256': {'model.gguf': hashlib.sha256(b'abcd').hexdigest()}}
        self.config = {'artifact_cache': {'root': str(self.root), 'file_sizes': {'current': {'model.gguf': 4}},
                                         'free_margin_bytes': 0, 'download_workers': 1}, 'local_models': [self.profile]}
        names = {'cache_entry_sizes', 'ensure_artifact_space', 'download_cached_artifact'}
        nodes = [n for source in frozen_source.cells() for n in ast.parse(source).body
                 if isinstance(n, ast.FunctionDef) and n.name in names]
        self.namespace = {'Path': Path, 'CFG': self.config, 'hashlib': hashlib, 'shutil': shutil,
                          'requests': requests, 'time': SimpleNamespace(sleep=lambda _: None), 'RUNS': self.root,
                          'now': lambda: 'fixture', 'append_jsonl': lambda *a: None,
                          'load_json': lambda p: json.loads(p.read_text())}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), 'notebook', 'exec'), self.namespace)

    def test_resume_prefix_with_exact_range_and_checksum(self):
        path = Path(self.profile['artifact_local_paths']['model.gguf'])
        path.parent.mkdir()
        path.with_suffix('.part').write_bytes(b'ab')
        def get(url, headers, timeout):
            self.assertEqual(headers['Range'], 'bytes=2-3')
            return SimpleNamespace(status_code=206, headers={'Content-Range': 'bytes 2-3/4'},
                                   content=b'cd', raise_for_status=lambda: None)
        self.namespace['requests'] = SimpleNamespace(get=get, RequestException=requests.RequestException)
        self.namespace['download_cached_artifact'](self.profile, 'model.gguf')
        self.assertEqual(path.read_bytes(), b'abcd')

    def test_wrong_range_never_becomes_loadable_weight(self):
        def get(*a, **kw):
            return SimpleNamespace(status_code=206, headers={'Content-Range': 'bytes 1-4/4'},
                                   content=b'abcd', raise_for_status=lambda: None)
        self.namespace['requests'] = SimpleNamespace(get=get, RequestException=requests.RequestException)
        with self.assertRaisesRegex(AssertionError, 'Wrong artifact range'):
            self.namespace['download_cached_artifact'](self.profile, 'model.gguf')
        self.assertFalse(Path(self.profile['artifact_local_paths']['model.gguf']).exists())

    def test_eviction_preserves_unrelated_files(self):
        old = {'id': 'old', 'artifact': {'repo': 'fixture/old', 'revision': 'fixed', 'files': ['old.gguf']}}
        self.config['local_models'].append(old)
        folder = self.root / 'old'
        folder.mkdir()
        (folder / 'artifact.json').write_text(json.dumps(old['artifact']))
        weight = folder / 'old.gguf'
        weight.write_bytes(b'old')
        unrelated = folder / 'notes.txt'
        unrelated.write_text('keep')
        self.namespace['shutil'] = SimpleNamespace(disk_usage=lambda _: SimpleNamespace(free=0 if weight.exists() else 100))
        self.namespace['ensure_artifact_space'](self.profile)
        self.assertFalse(weight.exists())
        self.assertEqual(unrelated.read_text(), 'keep')

    def test_runtime_lock_prevents_overlapping_cache_owners(self):
        node = next(n for source in frozen_source.cells()
                    for n in ast.parse(source).body
                    if isinstance(n, ast.ClassDef) and n.name == 'LocalRuntime')
        def before_model_load(_):
            raise LookupError('fixture stops before model loading')
        self.namespace.update(pin_and_download=before_model_load, stop_process=lambda _: None)
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'notebook', 'exec'), self.namespace)
        runtime = self.namespace['LocalRuntime']
        first, second = runtime({'backend': 'llama.cpp'}, 'fixture'), runtime({'backend': 'llama.cpp'}, 'fixture')
        try:
            with self.assertRaises(LookupError):
                first.start()
            with self.assertRaisesRegex(RuntimeError, 'Another local model runtime'):
                second.start()
            first.close()
            with self.assertRaises(LookupError):
                second.start()
        finally:
            first.close()
            second.close()


if __name__ == '__main__':
    unittest.main()
