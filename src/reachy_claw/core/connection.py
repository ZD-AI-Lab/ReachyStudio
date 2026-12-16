"""Connection lifecycle.

Sprint 0 produced three hard requirements that live here:

* **Fail fast when the robot is held by someone else.**  The SDK hangs for
  minutes when the Control app owns the robot; the Bridge must say so in
  seconds, with the command that fixes it.
* **Never rely on ``__del__``.**  SDK teardown can block 25s+ and leak
  sockets, so shutdown is explicit and bounded.
* **Reconnect without restarting the agent.**  A brief network drop must not
  require restarting OpenClaw.
"""

from __future__ import annotations

import asyncio
import logging

from ..backend.base import RobotBackend, RobotStatus
from .config import Config
from .errors import NotConnected, RobotBusy, RobotUnreachable

logger = logging.getLogger("reachy_claw.connection")


class ConnectionManager:
    """Owns the backend's connection state and the reconnect policy."""

    def __init__(self, backend: RobotBackend, config: Config) -> None:
        self._backend = backend
        self._config = config
        self._lock = asyncio.Lock()
        self._reconnecting = False
        self._was_connected = False
        self._last_error: str | None = None
        #: Mid-session drops since the process started, and when the last one
        #: was. "Connected" on its own is not the same as "working": a link
        #: that drops every few minutes answers every status request between
        #: drops and loses the audio pushed across it, which reaches a person
        #: as a robot that reported success and did nothing.
        self.drops = 0
        self.last_drop_at: float | None = None

    @property
    def backend(self) -> RobotBackend:
        return self._backend

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def is_connected(self) -> bool:
        live = self._backend.is_connected()
        self._note_transition(live)
        return live

    def _note_transition(self, live: bool) -> None:
        """Record a mid-session drop, as distinct from a failure to connect.

        Without this the status page says "disconnected" and gives no reason,
        which is not something anyone can act on.
        """
        import time as _time

        if live:
            self._was_connected = True
        elif self._was_connected:
            self._was_connected = False
            self._last_error = "lost the connection to the robot"
            self.drops += 1
            self.last_drop_at = _time.time()

    async def connect(self) -> None:
        async with self._lock:
            if self._backend.is_connected():
                return
            try:
                await self._backend.connect()
                self._last_error = None
                self._was_connected = True
            except (RobotBusy, RobotUnreachable) as exc:
                self._last_error = exc.message
                raise

    async def disconnect(self) -> None:
        async with self._lock:
            await self._backend.disconnect()

    async def reset(self) -> None:
        """Safe recovery: drop the connection and take it up again."""
        logger.info("resetting connection")
        try:
            await self._backend.disconnect()
        except Exception:
            logger.exception("disconnect during reset failed (continuing)")
        await self.connect()

    async def get_status(self) -> RobotStatus:
        if not self.is_connected():
            return RobotStatus(connected=False)
        return await self._backend.get_status()

    async def check_alive(self) -> bool:
        """Probe the link rather than trusting the handle.

        Holding a client object is not the same as having a working link: after
        the daemon restarts the object is still there, so a supervisor that only
        asks is_connected() sees a healthy connection and never reconnects. The
        dead link then surfaces on the next real command, minutes later.
        """
        if not self._backend.is_connected():
            return False
        try:
            await self._backend.get_status()
            return True
        except Exception as exc:
            logger.info("liveness probe failed (%s); dropping the connection", exc)
            self._last_error = f"lost the connection to the robot: {exc}"
            self._was_connected = False
            try:
                await self._backend.disconnect()
            except Exception:
                logger.debug("disconnect during probe failure", exc_info=True)
            return False

    async def ensure_connected(self) -> None:
        """Connect, retrying with backoff. Raises the last error if all fail."""
        if self._backend.is_connected():
            return
        if self._reconnecting:
            # Another caller is already reconnecting; wait for it to settle.
            while self._reconnecting:
                await asyncio.sleep(0.05)
            if self._backend.is_connected():
                return

        self._reconnecting = True
        try:
            last: Exception | None = None
            backoff = self._config.timeouts.reconnect_backoff_s
            for attempt, delay in enumerate(backoff, start=1):
                try:
                    await self.connect()
                    logger.info("reconnected on attempt %d", attempt)
                    return
                except RobotBusy:
                    # Someone else holds the robot; retrying will not help.
                    raise
                except Exception as exc:
                    last = exc
                    logger.warning(
                        "connect attempt %d/%d failed (%s); retrying in %.1fs",
                        attempt, len(backoff), exc, delay,
                    )
                    await asyncio.sleep(delay)
            if last is not None:
                raise last
            raise NotConnected("Could not establish a connection")
        finally:
            self._reconnecting = False

    async def __aenter__(self) -> ConnectionManager:
        await self.connect()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.disconnect()
