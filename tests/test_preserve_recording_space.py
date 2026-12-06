import gzip
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('space_ops', Path(__file__).resolve().parents[1] / 'ops/preserve_recording_space.py')
ops = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ops)


class PreserveTests(unittest.TestCase):
    def test_archive_roundtrip_and_active_file_is_not_touched(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'record.jsonl'
            payload = b'{"sequence":1}\n' * 10000
            path.write_bytes(payload)
            st = path.stat()
            self.assertIsNone(ops.compress_verified(path, {(st.st_dev, st.st_ino)}))
            self.assertEqual(path.read_bytes(), payload)
            with patch.object(ops, 'opened_inodes', return_value=set()), patch.object(ops.os, 'geteuid', return_value=1, create=True):
                result = ops.compress_verified(path, set())
            self.assertFalse(path.exists())
            self.assertEqual(gzip.decompress(Path(str(path) + '.gz').read_bytes()), payload)
            self.assertLess(result['compressed_bytes'], result['original_bytes'])

    def test_verification_failure_preserves_original(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'record.jsonl'
            path.write_bytes(b'important evidence')
            with patch.object(ops.gzip, 'open', side_effect=OSError('damaged archive')):
                with self.assertRaises(OSError):
                    ops.compress_verified(path, set())
            self.assertEqual(path.read_bytes(), b'important evidence')
            self.assertFalse(Path(str(path) + '.gz').exists())
            self.assertFalse(Path(str(path) + '.gz.pending').exists())

    def test_file_opened_during_compression_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'record.jsonl'
            path.write_bytes(b'still active')
            st = path.stat()
            with patch.object(ops, 'opened_inodes', return_value={(st.st_dev, st.st_ino)}):
                with self.assertRaises(RuntimeError):
                    ops.compress_verified(path, set())
            self.assertEqual(path.read_bytes(), b'still active')
            self.assertFalse(Path(str(path) + '.gz').exists())

    def test_foreign_pending_archive_is_not_deleted(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'record.jsonl'
            path.write_bytes(b'evidence')
            pending = Path(str(path) + '.gz.pending')
            pending.write_bytes(b'another operation')
            with self.assertRaises(FileExistsError):
                ops.compress_verified(path, set())
            self.assertEqual(pending.read_bytes(), b'another operation')
            self.assertEqual(path.read_bytes(), b'evidence')


if __name__ == '__main__':
    unittest.main()
