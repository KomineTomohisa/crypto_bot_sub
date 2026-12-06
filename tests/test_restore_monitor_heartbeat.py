import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import os

s = importlib.util.spec_from_file_location('restore', Path(__file__).resolve().parents[1] / 'ops/restore_monitor_heartbeat.py')
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)


class RestoreTests(unittest.TestCase):
    def test_restores_only_pause_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'config'
            expected = 'OTHER="keep unchanged"\n# comment\n'
            p.write_text(expected + 'MONITOR_HEARTBEAT_PAUSED=1\n', encoding='utf-8')
            with patch.object(m.os, 'fchmod', create=True):
                self.assertTrue(m.restore_config(p))
            self.assertEqual(p.read_text(), expected)
            self.assertFalse(m.restore_config(p))

    def test_atomic_replace_failure_keeps_original(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'config'
            original = 'KEY=value\nMONITOR_HEARTBEAT_PAUSED=1\n'
            p.write_text(original)
            with patch.object(m.os, 'fchmod', create=True), patch.object(m.os, 'replace', side_effect=OSError()):
                with self.assertRaises(OSError): m.restore_config(p)
            self.assertEqual(p.read_text(), original)
            self.assertEqual(list(Path(directory).iterdir()), [p])


if __name__ == '__main__': unittest.main()
