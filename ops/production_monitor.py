"""Independent, read-only checks; SMTP delivery never uses the trading DB."""
import argparse
from datetime import datetime, timezone, timedelta
from email.message import EmailMessage
import json
import os
from pathlib import Path
import re
import shutil
import smtplib
import ssl
import subprocess
import tempfile
import time
import urllib.request
from urllib.parse import urlsplit
from uuid import UUID


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def heartbeat(checks):
    """Send no operational data, and never signal success on an unhealthy run."""
    url = os.environ.get('MONITOR_HEARTBEAT_URL', '')
    if not url:
        return 'unconfigured'
    if os.environ.get('MONITOR_HEARTBEAT_PAUSED') == '1':
        return 'paused'
    if not checks or not all(item[0] for item in checks.values()):
        return 'withheld_unhealthy'
    parts = urlsplit(url)
    if (parts.scheme != 'https' or parts.netloc != 'hc-ping.com'
            or parts.query or parts.fragment):
        raise ValueError('Unsupported heartbeat endpoint')
    identifier = parts.path.removeprefix('/')
    if str(UUID(identifier)) != identifier:
        raise ValueError('Invalid heartbeat identifier')
    opener = urllib.request.build_opener(NoRedirect())
    with opener.open(urllib.request.Request(url, method='GET'), timeout=8) as response:
        # Healthchecks can return HTTP 200 even for invalid or rate-limited IDs.
        if response.status != 200 or response.read(128).strip() != b'OK':
            raise RuntimeError('Heartbeat not acknowledged')
    return 'sent'


def check(command):
    try:
        return subprocess.run(command, capture_output=True, timeout=8).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def cycle_age(path, now):
    latest = None
    try:
        with path.open('rb') as stream:
            stream.seek(max(0, path.stat().st_size - 8 * 1024 * 1024))
            for raw in stream:
                line = raw.decode('utf-8', 'replace')
                if '次のサイクルまで' not in line:
                    continue
                match = re.match(r'^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)', line)
                if match:
                    latest = datetime.strptime(match[1], '%Y-%m-%d %H:%M:%S').replace(tzinfo=timezone(timedelta(hours=9))).timestamp()
    except OSError:
        return None
    return now - latest if latest is not None else None


def collect(root, now):
    age = cycle_age(root / 'logs/crypto_bot_real.log', now)
    free = shutil.disk_usage(root).free
    return {
        'database': (check(['systemctl', 'is-active', '--quiet', 'postgresql@14-main.service']) and check(['pg_isready', '-h', '127.0.0.1', '-p', '5432', '-t', '3']), 'PostgreSQL service and connection readiness'),
        'disk': (free >= 2 * 1024**3, 'Free disk: %.2f GiB; threshold: 2 GiB' % (free / 1024**3)),
        'analysis': (check(['systemctl', 'is-active', '--quiet', 'crypto_bot_live.service']) and age is not None and 0 <= age <= 900, 'Last completed cycle age: %s seconds; threshold: 900' % (round(age) if age is not None else 'unknown')),
    }


def notify(subject, body):
    sender = os.environ['EMAIL_ADDRESS_PIP']
    recipient = os.environ['MONITOR_RECIPIENT']
    msg = EmailMessage()
    msg['From'], msg['To'], msg['Subject'] = sender, recipient, subject
    msg.set_content(body)
    with smtplib.SMTP('smtp.gmail.com', 587, timeout=15) as smtp:
        smtp.ehlo()
        smtp.starttls(context=ssl.create_default_context())
        smtp.ehlo()
        smtp.login(sender, os.environ['EMAIL_PASSWORD_PIP'])
        smtp.send_message(msg)


def process(checks, state, now, send):
    """Persist acknowledged transitions only; retries have a separate cooldown."""
    errors = False
    for name, (healthy, detail) in checks.items():
        item = state.setdefault(name, {})
        prior = item.get('notified_healthy', True)
        if healthy == prior:
            continue
        if now - item.get('last_attempt', -float('inf')) < 300:
            continue
        item['last_attempt'] = now
        try:
            send('[crypto bot] %s: %s' % ('RECOVERED' if healthy else 'ALERT', name), detail + '\nChecked: ' + datetime.fromtimestamp(now, timezone.utc).isoformat())
            item['notified_healthy'] = healthy
        except Exception as exc:
            # Never log credentials, SMTP responses, or environment values.
            print(json.dumps({'notification_failed': name, 'type': type(exc).__name__}), flush=True)
            errors = True
    return errors


def save(path, state):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix='.monitor-')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('/home/crypto/crypto_bot'))
    parser.add_argument('--state', type=Path, default=Path('/var/lib/crypto-production-monitor/state.json'))
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    now = time.time()
    checks = collect(args.root, now)
    print(json.dumps({k: {'healthy': v[0], 'detail': v[1]} for k, v in checks.items()}), flush=True)
    if args.dry_run:
        return 0 if all(v[0] for v in checks.values()) else 1
    heartbeat_failed = False
    try:
        print(json.dumps({'heartbeat': heartbeat(checks)}), flush=True)
    except Exception as exc:
        print(json.dumps({'heartbeat_failed': type(exc).__name__}), flush=True)
        heartbeat_failed = True
    # systemd prevents overlapping runs; a corrupt state fails visibly instead
    # of silently resetting acknowledged incidents.
    state = json.loads(args.state.read_text()) if args.state.exists() else {}
    errors = process(checks, state, now, notify)
    save(args.state, state)
    return 1 if errors or heartbeat_failed or not all(v[0] for v in checks.values()) else 0


if __name__ == '__main__':
    raise SystemExit(main())
