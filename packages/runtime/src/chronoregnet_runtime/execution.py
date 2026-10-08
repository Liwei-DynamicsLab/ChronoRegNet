"""Process locks and immutable failure records for local run directories."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
import hashlib
import inspect
import json
import os
from pathlib import Path
import socket
import uuid
import warnings

_active = ContextVar('active_stage', default=None)


def file_record(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for data in iter(lambda: handle.read(8 << 20), b''):
            digest.update(data)
    return dict(path=str(path.resolve()), bytes=path.stat().st_size, sha256=digest.hexdigest())


@contextmanager
def output_lock(output):
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    path = output.with_name('.' + output.name + '.lock')
    with path.open('a+b') as handle:
        if path.stat().st_size == 0:
            handle.write(b'\0')
            handle.flush()
        handle.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f'Another writer holds the output lock: {output}') from error
        try:
            handle.seek(1)
            handle.truncate()
            owner = dict(pid=os.getpid(), host=socket.gethostname(), output=str(output),
                         acquired_utc=datetime.now(timezone.utc).isoformat())
            handle.write(json.dumps(owner).encode('utf-8'))
            handle.flush()
            yield
        finally:
            handle.seek(0)
            if os.name == 'nt':
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    # Keep the inode: removing a lock file permits two processes to lock different files.


def mark_started(output):
    state = _active.get()
    if state is not None and state['output'] == Path(output).resolve():
        state['started'] = True


def guarded_stage(output_argument, stage):
    def decorate(function):
        signature = inspect.signature(function)

        @wraps(function)
        def wrapped(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            first, *attributes = output_argument.split('.')
            value = bound.arguments[first]
            for name in attributes:
                value = getattr(value, name)
            output = Path(value).resolve()
            with output_lock(output):
                state = dict(output=output, started=False)
                token = _active.set(state)
                try:
                    return function(*args, **kwargs)
                except BaseException as error:
                    if state['started']:
                        from .failure import record_failure
                        try:
                            record_failure(output, stage, error,
                                code=file_record(inspect.getsourcefile(function)))
                        except Exception as evidence_error:
                            warnings.warn(f'Failure evidence could not be completed: {evidence_error}', RuntimeWarning)
                    raise
                finally:
                    _active.reset(token)
        return wrapped
    return decorate


def new_failure_directory(output):
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
    destination = Path(output) / 'failures' / (stamp + '_' + uuid.uuid4().hex[:8])
    destination.mkdir(parents=True, exist_ok=False)
    return destination
