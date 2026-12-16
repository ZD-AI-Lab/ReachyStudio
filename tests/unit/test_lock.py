"""Single-instance protection must survive crashes and PID reuse."""

import os
import subprocess
import sys

import pytest

from reachy_claw.core.lock import AlreadyRunning, SingleInstance


def test_stale_pid_of_a_live_unrelated_process_does_not_block_start(tmp_path):
    path = tmp_path / "bridge.pid"
    path.write_text(str(os.getpid()))
    with SingleInstance(path):
        with pytest.raises(AlreadyRunning):
            SingleInstance(path).acquire()
    with SingleInstance(path):
        assert path.read_text() == str(os.getpid())


def test_killed_owner_releases_the_lock_without_cleanup(tmp_path):
    path = tmp_path / "bridge.pid"
    child = subprocess.Popen(
        [sys.executable, "-c",
         "import sys, time; from reachy_claw.core.lock import SingleInstance; "
         "lock = SingleInstance(sys.argv[1]); lock.acquire(); "
         "print('ready', flush=True); time.sleep(60)", str(path)],
        stdout=subprocess.PIPE, text=True,
    )
    try:
        assert child.stdout.readline().strip() == "ready"
        with pytest.raises(AlreadyRunning):
            SingleInstance(path).acquire()
        child.kill()
        child.wait(timeout=5)
        with SingleInstance(path):
            assert path.read_text() == str(os.getpid())
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=5)
        child.stdout.close()
