"""Remove a heartbeat test pause without touching credentials or trading."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile


def restore_config(path):
    original = path.read_text(encoding='utf-8')
    lines = original.splitlines(keepends=True)
    updated = ''.join(line for line in lines if line.partition('=')[0].strip() != 'MONITOR_HEARTBEAT_PAUSED')
    if original == updated:
        return False
    info = path.stat()
    fd, name = tempfile.mkstemp(prefix='.restore-heartbeat-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='') as stream:
            os.fchmod(stream.fileno(), info.st_mode & 0o777)
            if hasattr(os, 'geteuid') and os.geteuid() == 0:
                os.fchown(stream.fileno(), info.st_uid, info.st_gid)
            stream.write(updated)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=Path('/etc/crypto-production-monitor.env'))
    parser.add_argument('--skip-monitor-start', action='store_true', help='For isolated scheduling tests only')
    args = parser.parse_args()
    restore_config(args.config)
    if not args.skip_monitor_start:
        subprocess.run(['systemctl', 'start', 'crypto-production-monitor.service'], check=True, capture_output=True, timeout=100)
    print('Heartbeat test pause removed', flush=True)


if __name__ == '__main__':
    main()
