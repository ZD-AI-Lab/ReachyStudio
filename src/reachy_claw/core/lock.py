"""One Bridge process at a time.

Robot contention has caused four separate failures in this project: the
Control app holding the daemon, leaked probe processes, two ``serve``
processes at once, and a long-lived session whose cached state had drifted.
Each presented as something else — a hang, a timeout, two endpoints
disagreeing about whether the robot could move.

A second Bridge is never what someone means to start, so it is refused, and
the message names the process already holding the robot.
"""

from __future__ import annotations

import atexit
import fcntl
import os
from pathlib import Path
from typing import TextIO


class AlreadyRunning(RuntimeError):
    pass


class SingleInstance:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._file: TextIO | None = None

    def acquire(self) -> None:
        if self._file is not None:
            raise AlreadyRunning(f"this Bridge already holds {self.path}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.seek(0)
            pid = handle.read().strip() or "unknown"
            handle.close()
            raise AlreadyRunning(
                f"another Bridge is already running (pid {pid}). Two processes "
                "would compete for the robot; stop that one first."
            ) from None
        except BaseException:
            handle.close()
            raise
        # PID text is diagnostic only: after a reboot the same number can
        # belong to Docker or another unrelated process. The OS owns the lock
        # and releases it even when the Bridge crashes or is killed.
        try:
            handle.seek(0)
            handle.truncate()
            handle.write(str(os.getpid()))
            handle.flush()
        except BaseException:
            handle.close()
            raise
        self._file = handle
        atexit.register(self.release)

    def release(self) -> None:
        handle, self._file = self._file, None
        if handle is None:
            return
        atexit.unregister(self.release)
        try:
            handle.seek(0)
            handle.truncate()
            handle.flush()
        finally:
            # Keep the inode: unlinking lets another process lock a different
            # file while a contender still holds the original open inode.
            handle.close()

    def __enter__(self) -> SingleInstance:
        self.acquire()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()
