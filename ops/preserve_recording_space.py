"""Losslessly compress inactive records; never remove trading data or blobs."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import time


def opened_inodes():
    result = set()
    for fd in Path('/proc').glob('[0-9]*/fd/*'):
        try:
            st = fd.stat()
            result.add((st.st_dev, st.st_ino))
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            pass
    return result


def compress_verified(path, opened):
    before = path.stat()
    if (before.st_dev, before.st_ino) in opened:
        return None
    target = Path(str(path) + '.gz')
    temporary = Path(str(target) + '.pending')
    if target.exists():
        raise RuntimeError('Existing archive requires verification: ' + path.name)
    original = hashlib.sha256()
    created = False
    try:
        with path.open('rb') as src, temporary.open('xb') as raw:
            created = True
            with gzip.GzipFile(fileobj=raw, mode='wb', compresslevel=1, mtime=0) as dst:
                while chunk := src.read(1024 * 1024):
                    original.update(chunk)
                    dst.write(chunk)
            raw.flush()
            os.fsync(raw.fileno())
        check = hashlib.sha256()
        with gzip.open(temporary, 'rb') as stream:
            while chunk := stream.read(1024 * 1024):
                check.update(chunk)
        after = path.stat()
        if (original.digest() != check.digest() or
                (before.st_ino, before.st_size, before.st_mtime_ns) !=
                (after.st_ino, after.st_size, after.st_mtime_ns) or
                (after.st_dev, after.st_ino) in opened_inodes()):
            raise RuntimeError('Record changed or archive verification failed')
        os.chmod(temporary, before.st_mode & 0o777)
        if os.geteuid() == 0:
            os.chown(temporary, before.st_uid, before.st_gid)
        os.replace(temporary, target)
        path.unlink()
        return dict(file=str(path), original_bytes=before.st_size,
                    compressed_bytes=target.stat().st_size,
                    original_sha256=original.hexdigest())
    finally:
        if created:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('/home/crypto/crypto_bot'))
    args = parser.parse_args()
    root = args.root.resolve()
    opened = opened_inodes()
    # Keep the latest two days directly available. Blobs and saved state remain
    # in place, so any archived journal can be restored for replay without loss.
    cutoff = time.time() - 48 * 3600
    candidates = list((root / 'logs').glob('crypto_bot_real.log.20*'))
    candidates += list((root / 'logs/input_events').glob('*.jsonl'))
    candidates += list((root / 'shadow').glob('*/observations/*.jsonl'))
    for path in sorted(candidates):
        if path.is_symlink() or not path.is_file() or path.suffix == '.gz':
            continue
        if not path.resolve().is_relative_to(root):
            raise RuntimeError('Record escaped application root')
        if path.stat().st_mtime >= cutoff:
            continue
        result = compress_verified(path, opened)
        if result:
            print(json.dumps(result), flush=True)
    free = shutil.disk_usage(root).free
    print(json.dumps(dict(free_bytes=free, reserve_bytes=2 * 1024**3)), flush=True)
    # A failed unit makes low capacity visible without stopping position protection.
    return 0 if free >= 2 * 1024**3 else 2


if __name__ == '__main__':
    raise SystemExit(main())
