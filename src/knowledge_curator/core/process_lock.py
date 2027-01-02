"""Process-held OS lock: the primary single-worker guard on one host.

An exclusive, non-blocking flock on a lockfile next to the database file.
The kernel releases it when the holding process dies, so no clock or expiry
is involved: holding it proves no other live worker on this host uses the
database. In-memory databases have no file and get a no-op lock.
"""

import contextlib
import fcntl
import os
from pathlib import Path

MEMORY_DB = ":memory:"


class ProcessLock:
    """Exclusive flock held for the lifetime of a worker."""

    def __init__(self, path: Path | None) -> None:
        """Lock path (None: no-op lock that is always held)."""
        self.path = path
        self._fd: int | None = None

    @classmethod
    def for_database(cls, db_path: Path) -> "ProcessLock":
        """Lock for a database file (no-op for an in-memory database)."""
        if not isinstance(db_path, Path) or str(db_path) in ("", MEMORY_DB):
            return cls(None)
        return cls(db_path.with_name(db_path.name + ".lock"))

    @property
    def enforced(self) -> bool:
        """True when this is a real OS lock (not the in-memory no-op)."""
        return self.path is not None

    @property
    def held(self) -> bool:
        """True while this process holds the lock."""
        return self.path is None or self._fd is not None

    def acquire(self) -> bool:
        """Take the lock without blocking; False if another holder has it."""
        if self.held or self.path is None:
            return True
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return False
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd
        return True

    def release(self) -> None:
        """Drop the lock (no-op if not held)."""
        if self._fd is None:
            return
        fd, self._fd = self._fd, None
        try:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
