"""One capture stream, a background listener that steps aside, and everyone else."""

import asyncio
import time

import pytest

from reachy_claw.core import microphone
from reachy_claw.core.microphone import MicrophoneGate


async def test_with_nobody_in_the_background_the_foreground_does_not_wait():
    gate = MicrophoneGate()
    began = time.monotonic()
    async with gate.foreground():
        assert gate.wanted
    assert time.monotonic() - began < 0.05
    assert not gate.wanted


async def test_the_foreground_waits_for_the_background_to_let_go():
    gate = MicrophoneGate()
    gate.recording()
    entered = asyncio.Event()

    async def listen_once():
        async with gate.foreground():
            entered.set()

    task = asyncio.ensure_future(listen_once())
    await asyncio.sleep(0.05)
    assert gate.wanted and not entered.is_set(), "recorded alongside the background"

    gate.released()
    await asyncio.wait_for(entered.wait(), 1)
    await task


async def test_the_background_is_told_when_it_may_come_back():
    gate = MicrophoneGate()
    async with gate.foreground():
        waiting = asyncio.ensure_future(gate.wait_until_free())
        await asyncio.sleep(0.02)
        assert not waiting.done()
    await asyncio.wait_for(waiting, 1)


async def test_two_foreground_users_keep_the_background_out_until_both_finish():
    gate = MicrophoneGate()
    async with gate.foreground():
        async with gate.foreground():
            pass
        assert gate.wanted, "the first one is still listening"
    assert not gate.wanted


async def test_a_stuck_background_listener_cannot_stop_a_turn(monkeypatch):
    """Recording anyway beats a conversation turn that never starts."""
    monkeypatch.setattr(microphone, "YIELD_TIMEOUT_S", 0.1)
    gate = MicrophoneGate()
    gate.recording()                     # and never releases
    async with gate.foreground():
        pass                              # got here, after the timeout
