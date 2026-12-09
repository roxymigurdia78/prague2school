"""Persist active execution time across pauses and worker termination."""
from contextlib import contextmanager
import json
import math
from threading import Event, Thread
import time

from streetlab.atomic_json import save_json


def seconds(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else 0


def watched_number(path, field, fallback, *, section=None):
    """Read an atomically updated number, reusing it between file changes."""
    cached, stamp = fallback, None

    def value():
        nonlocal cached, stamp
        try:
            metadata = path.stat()
            revision = (metadata.st_mtime_ns, metadata.st_ino)
            if revision != stamp:
                data = json.loads(path.read_text(encoding='utf-8'))
                fields = data.get(section, {}) if section else data
                cached = seconds(fields.get(field)) or fallback
                stamp = revision
        except (OSError, ValueError, AttributeError):
            pass
        return cached

    return value


def remaining(clock, limit, now):
    elapsed = seconds(clock.get('elapsed_seconds'))
    updated = seconds(clock.get('updated_at'))
    if updated and clock.get('status') == 'active':
        elapsed += max(0, now - updated)
    return max(0, limit - elapsed)


@contextmanager
def record(path, used, limit):
    start = time.monotonic()

    def save(status):
        elapsed = used + max(0, time.monotonic() - start)
        updated = time.time()
        limit_seconds = limit() if callable(limit) else limit
        save_json(path, {'status': status, 'elapsed_seconds': elapsed, 'updated_at': updated,
                         'limit_seconds': limit_seconds,
                         'deadline_at': updated + max(0, limit_seconds - elapsed)})

    stopped = Event()

    def checkpoint():
        while not stopped.wait(1 if callable(limit) else 5):
            save('active')

    save('active')
    writer = Thread(target=checkpoint, daemon=True)
    writer.start()
    status = 'interrupted'
    try:
        yield
        status = 'complete'
    finally:
        stopped.set()
        writer.join()
        save(status)
