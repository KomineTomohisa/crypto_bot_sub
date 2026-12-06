import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch, MagicMock

s = importlib.util.spec_from_file_location('monitor', Path(__file__).resolve().parents[1] / 'ops/production_monitor.py')
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)


class MonitorTests(unittest.TestCase):
    def test_heartbeat_only_on_health_and_explicitly_configured(self):
        url = 'https://hc-ping.com/12345678-1234-1234-1234-123456789abc'
        with patch.dict(m.os.environ, {}, clear=True), patch.object(m.urllib.request, 'build_opener') as build:
            self.assertEqual(m.heartbeat({'db': (True, '')}), 'unconfigured')
            build.assert_not_called()
        with patch.dict(m.os.environ, {'MONITOR_HEARTBEAT_URL': url}, clear=True), patch.object(m.urllib.request, 'build_opener') as build:
            self.assertEqual(m.heartbeat({'db': (False, '')}), 'withheld_unhealthy')
            self.assertEqual(m.heartbeat({}), 'withheld_unhealthy')
            build.assert_not_called()
            response = build.return_value.open.return_value.__enter__.return_value
            response.status = 200; response.read.return_value = b'OK'
            self.assertEqual(m.heartbeat({'db': (True, '')}), 'sent')
            self.assertEqual(build.return_value.open.call_args.kwargs['timeout'], 8)
            response.read.return_value = b'OK (not found)'
            with self.assertRaises(RuntimeError): m.heartbeat({'db': (True, '')})

    def test_heartbeat_pause_invalid_urls_and_redirect(self):
        with patch.dict(m.os.environ, {'MONITOR_HEARTBEAT_URL': 'https://hc-ping.com/test', 'MONITOR_HEARTBEAT_PAUSED': '1'}, clear=True), patch.object(m.urllib.request, 'build_opener') as build:
            self.assertEqual(m.heartbeat({'db': (True, '')}), 'paused')
            build.assert_not_called()
        for url in ('http://hc-ping.com/test', 'https://other.example/test', 'https://hc-ping.com/test', 'https://hc-ping.com/test?key=secret'):
            with patch.dict(m.os.environ, {'MONITOR_HEARTBEAT_URL': url}, clear=True), patch.object(m.urllib.request, 'build_opener') as build:
                with self.assertRaises(ValueError): m.heartbeat({'db': (True, '')})
                build.assert_not_called()
        self.assertIsNone(m.NoRedirect().redirect_request(None, None, 302, '', {}, 'https://example.com'))

    def test_alert_dedup_and_recovery(self):
        state = {}; send = Mock()
        m.process({'database': (False, 'down')}, state, 1000, send)
        m.process({'database': (False, 'down')}, state, 1600, send)
        self.assertEqual(send.call_count, 1)
        m.process({'database': (True, 'up')}, state, 1700, send)
        self.assertEqual(send.call_count, 2)
        self.assertIn('RECOVERED', send.call_args.args[0])

    def test_delivery_failure_retried_after_cooldown(self):
        state = {}; send = Mock(side_effect=OSError())
        self.assertTrue(m.process({'disk': (False, 'low')}, state, 1000, send))
        m.process({'disk': (False, 'low')}, state, 1100, send)
        self.assertEqual(send.call_count, 1)
        send.side_effect = None
        m.process({'disk': (False, 'low')}, state, 1300, send)
        self.assertEqual(send.call_count, 2)
        self.assertFalse(state['disk']['notified_healthy'])

    def test_jst_cycle_and_restart_state(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / 'log'
            p.write_text('2026-12-06 14:00:00,123 - INFO - 次のサイクルまで\n', encoding='utf-8')
            self.assertEqual(m.cycle_age(p, 1796533260), 60)
            state = Path(folder) / 'state.json'
            m.save(state, {'database': {'notified_healthy': False}})
            self.assertIn('false', state.read_text())


if __name__ == '__main__':
    unittest.main()
