"""Recovery checks use tiny fixtures, never an inference or commercial API."""
import hashlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/restore_encoder_weights.py'
SPEC = importlib.util.spec_from_file_location('weight_restore', SCRIPT)
restore = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(restore)


class EncoderWeightRestoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.payload = b'original checkpoint bytes'
        self.entry = {'path': 'models/encoder/seed_42/model.safetensors', 'checkpoint': 'seed_42',
                      'bytes': len(self.payload), 'sha256': hashlib.sha256(self.payload).hexdigest()}
        self.asset = {'state': 'uploaded', 'size': len(self.payload), 'url': 'https://api.github.com/test',
                      'digest': 'sha256:' + self.entry['sha256']}

    def test_download_is_atomic_and_checksum_verified(self):
        with patch.object(restore, 'open_github', return_value=io.BytesIO(self.payload)):
            restore.download(self.entry, self.asset, self.root, 'test-only')
        path = self.root / self.entry['path']
        self.assertEqual(path.read_bytes(), self.payload)
        self.assertFalse(path.with_suffix('.safetensors.partial').exists())

    def test_corrupt_download_leaves_no_weight_or_partial(self):
        with patch.object(restore, 'open_github', return_value=io.BytesIO(b'corrupt')):
            with self.assertRaisesRegex(AssertionError, 'checksum mismatch'):
                restore.download(self.entry, self.asset, self.root, 'test-only')
        path = self.root / self.entry['path']
        self.assertFalse(path.exists())
        self.assertFalse(path.with_suffix('.safetensors.partial').exists())

    def test_existing_different_weight_is_preserved(self):
        path = self.root / self.entry['path']
        path.parent.mkdir(parents=True)
        path.write_bytes(b'existing work')
        with self.assertRaisesRegex(AssertionError, 'refusing overwrite'):
            restore.download(self.entry, self.asset, self.root, 'test-only')
        self.assertEqual(path.read_bytes(), b'existing work')

    def test_path_traversal_is_rejected(self):
        entry = {**self.entry, 'path': '../model.safetensors'}
        with self.assertRaises(AssertionError):
            restore.weight_path(entry, self.root)

    def test_authorization_removed_on_storage_redirect(self):
        original = urllib.request.Request('https://api.github.com/releases/assets/1',
                                          headers={'Authorization': 'Bearer test-only'})
        redirected = restore.SafeRedirect().redirect_request(
            original, None, 302, 'Found', {}, 'https://release-assets.githubusercontent.com/blob')
        self.assertIsNone(redirected.get_header('Authorization'))


    def test_public_release_needs_no_token(self):
        with patch.object(urllib.request.OpenerDirector, 'open', return_value=io.BytesIO(b'{}')) as opened:
            restore.open_github('https://api.github.com/repos/o/r/releases/tags/t', None)
        self.assertIsNone(opened.call_args.args[0].get_header('Authorization'))

    def test_private_release_without_access_explains_what_is_needed(self):
        manifest = {'repository': 'o/r', 'release_tag': 't', 'files': [self.entry]}
        error = urllib.error.HTTPError('https://api.github.com', 404, 'Not Found', {}, None)
        with patch.object(restore, 'github_token', return_value=None), \
                patch.object(restore, 'open_github', side_effect=error):
            with self.assertRaisesRegex(RuntimeError, 'GH_TOKEN'):
                restore.restore(manifest, self.root)

if __name__ == '__main__':
    unittest.main()
