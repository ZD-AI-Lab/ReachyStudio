"""Real hardware backend, wrapping the synchronous Reachy Mini SDK.

Sprint 0 findings encoded here:

* ``ReachyMini.__del__`` can block for 25s+ on teardown and leak ESTABLISHED
  sockets, so lifecycle is explicit and disconnect is bounded by a timeout.
* Construction blocks (WebRTC negotiation, and ~197s on a cold GStreamer
  registry), so it runs on a thread and never on the event loop.
* ``media_backend="default"`` resolves to WEBRTC for network connections,
  which is what makes the PC-only architecture work.
"""

from __future__ import annotations

import asyncio
import traceback
from contextlib import contextmanager
import logging
from typing import Any

from ..core.errors import MotionTimeout, NotConnected, RobotBusy, RobotUnreachable
from .base import HeadPose, RobotStatus

logger = logging.getLogger("reachy_claw.backend.reachy")

#: Failures that really do mean somebody else has the robot. "refused" used
#: to be in this list and was the cause of a bad hour: after a power cycle the
#: WebRTC signalling server did not come back, the SDK failed with a bare
#: ConnectionRefusedError from `get_producer_list`, and the operator was told
#: to quit an application that was not running, on a machine that was not the
#: problem. A refusal says a port is shut, never who shut it.
_BUSY_HINTS = ("did not receive a valid HTTP response", "InvalidMessage")

#: A refusal from the media stack: the daemon answers HTTP and holds the
#: robot quite happily, and the signalling server it hands clients to is not
#: listening. Recognised by where in the SDK it comes from, because the
#: exception itself is just an errno.
_SIGNALLING_FRAMES = ("get_producer_list", "find_producer_peer_id", "_init_webrtc")

# The SDK signals a dropped link with plain exceptions carrying these strings.
# They must become NotConnected so callers get a typed error and the manager
# knows to reconnect, instead of an untyped exception escaping the tool layer.
#: Pause before re-issuing a move the daemon did not acknowledge.
_GOTO_RETRY_DELAY_S = 0.05

_LOST_HINTS = (
    "Lost connection", "not connected", "Connection closed",
    "ConnectionClosed", "Broken pipe", "socket is closed",
)



@contextmanager
def _media_over(host: str):
    """Point the SDK's media stream at the address we are actually using.

    The SDK decides where to reach the robot's camera, microphone and speaker
    like this:

        signalling_host = daemon_status.wlan_ip or "localhost"

    and the daemon computes `wlan_ip` with `get_ip_address(ifname="wlan0")` —
    hardcoded to the Wi-Fi interface. So on a robot wired to this machine, the
    control connection goes over the cable and every byte of audio and video
    still goes over Wi-Fi. On this link that is the difference between 2 ms of
    jitter and 162 ms of it, which is what a person hears as stuttering
    speech. It also fails outright when the Wi-Fi address is not exempted from
    the local proxy, because only the address we configured ever is.

    There is no parameter for this. `MediaManager` is a module-level name in
    the SDK, so the value is replaced at the one point it is read, for the
    duration of one construction, and put back. Narrow and reversible beats
    editing a vendored package.

    This fixes where the connection is *negotiated*, not where the media
    *flows*. WebRTC's ICE offers every interface on both ends and takes a pair
    that works, so when the robot's Wi-Fi is on the same network as this
    machine's, the media goes over Wi-Fi anyway. Measured on 2026-09-14 with
    the robot's Wi-Fi at 198.51.100.195: 930 KB/s on Wi-Fi, 18 KB/s on the
    cable, and the microphone losing 19-42% of its audio whenever the Wi-Fi
    stuttered — while the control link reported zero drops. The 09-07
    measurement that looked like a fix had the robot's Wi-Fi on another
    network, where that pair could not connect.

    So on the cable, the robot's Wi-Fi goes off (`sudo nmcli radio wifi off`).
    An earlier version of this comment said that was not an alternative,
    because `wlan_ip` would fall back to "localhost". With this override in
    place that fallback never reaches the SDK: measured with the radio off,
    camera, microphone and speaker all work, 1101 KB/s on the cable, 0% loss.
    The daemon even keeps reporting its last Wi-Fi address, which is harmless.
    """
    from reachy_mini import reachy_mini as sdk

    original = sdk.MediaManager

    def forced(*args: Any, **kwargs: Any) -> Any:
        was = kwargs.get("signalling_host")
        if was != host:
            logger.info("media signalling: %s -> %s (the SDK reads wlan0)", was, host)
        kwargs["signalling_host"] = host
        return original(*args, **kwargs)

    sdk.MediaManager = forced
    try:
        yield
    finally:
        sdk.MediaManager = original


class ReachyBackend:
    """RobotBackend backed by the official SDK."""

    def __init__(
        self,
        host: str,
        port: int = 8000,
        *,
        media_backend: str = "default",
        connect_timeout_s: float = 8.0,
        disconnect_timeout_s: float = 5.0,
    ) -> None:
        self.host = host
        self.port = port
        self.media_backend = media_backend
        self.connect_timeout_s = connect_timeout_s
        self.disconnect_timeout_s = disconnect_timeout_s
        self._mini: Any | None = None
        self._session: Any | None = None

    # -- lifecycle ------------------------------------------------------
    def _exempt_from_proxy(self) -> None:
        """Add the robot to NO_PROXY before the SDK reads it.

        See core/proxy.py: with a proxy configured, the daemon connection is
        otherwise tunnelled through 127.0.0.1 and fails with an error that
        points nowhere near the cause.
        """
        from ..core.proxy import exempt_host

        for name in exempt_host(self.host):
            logger.info("added %s to %s", self.host, name)

    def _find_gstreamer_plugins(self) -> None:
        """Point at gst-plugins-rs before the SDK initialises GStreamer.

        See core/gstreamer.py: on Linux the media pipeline needs webrtcsrc,
        which no Ubuntu 24.04 package provides, and the failure reads as if
        the robot were at fault.
        """
        from ..core.gstreamer import ensure_rust_plugins

        added = ensure_rust_plugins()
        if added is not None:
            logger.info("added %s to GST_PLUGIN_PATH", added)

    def _construct(self) -> Any:
        from reachy_mini import ReachyMini

        with _media_over(self.host):
            return ReachyMini(
                host=self.host,
                port=self.port,
                media_backend=self.media_backend,
                connection_mode="network",
                timeout=self.connect_timeout_s,
            )

    async def connect(self) -> None:
        if self._mini is not None:
            return
        self._exempt_from_proxy()
        self._find_gstreamer_plugins()
        try:
            self._mini = await asyncio.to_thread(self._construct)
        except Exception as exc:
            text = str(exc)
            where = "".join(traceback.format_tb(exc.__traceback__))
            if "webrtcsrc" in text:
                # Reported by the SDK as a signalling failure, so it has to be
                # caught first: the robot is fine, this machine is missing a
                # plugin. See core/gstreamer.py.
                raise RobotUnreachable(
                    f"GStreamer here cannot build the media pipeline: the "
                    f"webrtcsrc element is missing ({text}). It comes from "
                    f"gst-plugins-rs, which Ubuntu 24.04 does not package. "
                    f"The robot carries a build for this architecture.",
                    remedy=(
                        f"scp -r pollen@{self.host}:/opt/gst-plugins-rs/lib/"
                        f"$(uname -m)-linux-gnu/gstreamer-1.0 "
                        f"~/gst-plugins-rs/ "
                        f"# then reconnect; the Bridge finds it there"
                    ),
                ) from exc
            if any(frame in where for frame in _SIGNALLING_FRAMES):
                raise RobotUnreachable(
                    f"The robot's WebRTC signalling server is not accepting "
                    f"connections ({text}). The daemon itself is fine — this "
                    f"is the media service it hands clients to, and it does "
                    f"not always come back after the robot is power-cycled.",
                    remedy=(
                        f"curl -X POST http://{self.host}:{self.port}"
                        f"/api/media/release && curl -X POST "
                        f"http://{self.host}:{self.port}/api/media/acquire"
                    ),
                ) from exc
            if any(h in text for h in _BUSY_HINTS):
                raise RobotBusy(
                    f"The daemon refused the SDK connection ({text}). Another "
                    f"client is most likely holding the robot.",
                    remedy="osascript -e 'quit app \"Reachy Mini Control\"'",
                ) from exc
            raise RobotUnreachable(
                f"Could not connect to the Reachy Mini daemon at "
                f"{self.host}:{self.port}: {text}",
                remedy=(
                    "Check NO_PROXY includes the robot IP, then "
                    f"curl http://{self.host}:{self.port}/api/daemon/status"
                ),
            ) from exc
        logger.info("connected to %s:%s (media=%s)", self.host, self.port, self.media_backend)

    async def disconnect(self) -> None:
        """Explicit, bounded teardown. Never rely on __del__."""
        mini, self._mini = self._mini, None
        if mini is None:
            return

        def _close() -> None:
            # Close the media pipelines too. Leaving them open made every
            # reconnect add another WebRTC audio chain — four were live at
            # once in one session — and speech became intermittent.
            try:
                media = getattr(mini, "media_manager", None)
                if media is not None:
                    media.close()
            except Exception as exc:
                logger.warning("closing media raised (ignored): %s", exc)
            try:
                mini.client.disconnect()
            except Exception as exc:  # teardown must never raise
                logger.warning("disconnect raised (ignored): %s", exc)

        try:
            await asyncio.wait_for(asyncio.to_thread(_close), self.disconnect_timeout_s)
        except asyncio.TimeoutError:
            logger.warning(
                "disconnect did not finish within %.1fs; abandoning the connection "
                "(known SDK teardown hang)", self.disconnect_timeout_s,
            )

    def is_connected(self) -> bool:
        return self._mini is not None

    def _require(self) -> Any:
        if self._mini is None:
            raise NotConnected("Not connected to the robot", remedy="Call connect() first")
        return self._mini

    # -- state ----------------------------------------------------------
    async def get_status(self) -> RobotStatus:
        if self._mini is None:
            return RobotStatus(connected=False)
        mini = self._mini

        def _read() -> RobotStatus:
            # wait=False, and the difference is not a micro-optimisation.
            #
            # The SDK's get_status() waits on a one-shot event that it clears
            # after every read, so each call blocks until the daemon pushes
            # its next status — measured at exactly 1000 ms, every time,
            # because that is the daemon's heartbeat. With the console page
            # and the supervisor both reading, whichever arrives first after a
            # push returns at once and the other waits a random slice of the
            # second. That is what the link round trip on the status page had
            # been reporting: 5-10 ms alternating with 500 ms, on a cable
            # whose real round trip is 2 ms.
            #
            # We do not need a fresh push. The motor mode below is read from
            # the daemon over HTTP precisely because it must be authoritative,
            # and everything else here is descriptive. So take the last status
            # received, and let the measurement mean what the status page says
            # it means.
            try:
                st = mini.client.get_status(wait=False)
            except (AssertionError, TypeError):
                # Nothing has arrived yet, or an SDK without the argument.
                st = mini.client.get_status()
            antennas = mini.get_present_antenna_joint_positions()
            # Which way the body is pointing: the head joint list carries the
            # base's own angle at index 0. RobotStatus has had a body_yaw
            # field all along and the real backend never filled it, so the
            # page could say where the antennas were but not which way the
            # robot was facing.
            #
            # Best effort, on purpose. This is a descriptive field, and an SDK
            # or a daemon that will not give it up must not be able to take
            # "connected" and "can move" down with it.
            body_yaw = None
            try:
                head_joints, _ = mini.get_current_joint_positions()
                if head_joints:
                    body_yaw = float(head_joints[0])
            except Exception as exc:
                logger.debug("no body yaw in this status: %s", exc)
            return RobotStatus(
                connected=True,
                daemon_version=getattr(st, "version", None),
                robot_name=getattr(st, "robot_name", None),
                wireless=getattr(st, "wireless_version", None),
                antennas=(float(antennas[0]), float(antennas[1])),
                body_yaw=body_yaw,
            )

        status = await asyncio.to_thread(_read)
        # Authoritative, so status and the motion path can never disagree.
        try:
            status.control_mode = await self.motor_mode()
        except Exception as exc:
            logger.warning("could not read the motor mode: %s", exc)
        return status

    # -- motion ---------------------------------------------------------
    @staticmethod
    def _matrix(pose: HeadPose | None):
        if pose is None:
            return None
        from reachy_mini.utils import create_head_pose

        return create_head_pose(
            x=pose.x, y=pose.y, z=pose.z,
            roll=pose.roll, pitch=pose.pitch, yaw=pose.yaw,
            degrees=True,
        )

    def _translate(self, exc: Exception) -> Exception:
        """Turn an SDK error into a typed one, and drop a dead connection."""
        text = str(exc)
        if isinstance(exc, TimeoutError):
            # The daemon did not acknowledge the move in time. The link is
            # still up, so do not tear the connection down over it.
            return MotionTimeout(
                f"The robot did not acknowledge the move in time: {text}",
                remedy="Retry; if it repeats, call reachy_reset_pose.",
            )
        if any(h.lower() in text.lower() for h in _LOST_HINTS):
            self._mini = None  # so is_connected() is honest and reconnect kicks in
            return NotConnected(
                f"Lost the connection to the robot: {text}",
                remedy="The Bridge will reconnect; retry the call.",
            )
        return exc

    async def goto(self, head=None, antennas=None, body_yaw=None, duration=0.5) -> None:
        mini = self._require()
        matrix = self._matrix(head)
        ants = list(antennas) if antennas is not None else None

        def _go() -> None:
            mini.goto_target(head=matrix, antennas=ants, body_yaw=body_yaw, duration=duration)

        # The daemon intermittently fails to acknowledge a move ("Task did not
        # complete in time") even while the robot is visibly executing it —
        # measured as a burst of failures after a run of successful moves.
        # One retry converts almost all of those into the move the caller
        # asked for; a keyframe that fails twice is a real failure.
        for attempt in (1, 2):
            try:
                await asyncio.to_thread(_go)
                return
            except TimeoutError as exc:
                if attempt == 2 or not self.is_connected():
                    raise self._translate(exc) from exc
                logger.info("move not acknowledged; retrying once")
                await asyncio.sleep(_GOTO_RETRY_DELAY_S)
            except Exception as exc:
                raise self._translate(exc) from exc

    def _rest(self) -> Any:
        """A keep-alive session that ignores the ambient proxy."""
        if self._session is None:
            import requests

            self._session = requests.Session()
            self._session.trust_env = False
        return self._session

    async def set_wobbling(self, enabled: bool) -> None:
        self._require()
        verb = "enable" if enabled else "disable"

        def _post() -> None:
            self._rest().post(
                f"http://{self.host}:{self.port}/api/media/wobbling/{verb}",
                timeout=5,
            ).raise_for_status()

        try:
            await asyncio.to_thread(_post)
        except Exception as exc:
            # Expression is not worth failing an utterance over.
            logger.warning("could not %s wobbling: %s", verb, exc)

    async def sound_direction(self) -> float | None:
        self._require()

        def _get() -> float | None:
            response = self._rest().get(
                f"http://{self.host}:{self.port}/api/state/doa", timeout=5
            )
            response.raise_for_status()
            body = response.json()
            # Measured: with the room quiet this endpoint keeps returning the
            # last angle it latched, with speech_detected false. Turning
            # towards it means turning towards something that stopped talking
            # minutes ago.
            if not body.get("speech_detected"):
                return None
            return body.get("angle")

        try:
            return await asyncio.to_thread(_get)
        except Exception as exc:
            logger.warning("could not read the sound direction: %s", exc)
            return None

    async def motor_mode(self) -> str:
        """Read the motor mode from the daemon, not from the status stream.

        The SDK's client.get_status() serves the last status received over the
        WebSocket. That value can go stale — a long-lived session that has
        survived reconnects reported "enabled" from its cache while the daemon
        said otherwise, and a motion then failed with the opposite answer to
        the one reachy_status had just given. The whole point of this check is
        to know whether the robot can really move, so it asks the daemon.
        """
        self._require()

        def _get() -> str:
            response = self._rest().get(
                f"http://{self.host}:{self.port}/api/motors/status", timeout=5
            )
            response.raise_for_status()
            return str(response.json().get("mode", ""))

        return await asyncio.to_thread(_get)

    async def motors_enabled(self) -> bool:
        return await self.motor_mode() == "enabled"

    async def enable_motors(self) -> None:
        """Enable torque only — no wake-up emote and no sound.

        The SDK's wake_up() also plays an animation and a sound, which is a
        surprising thing to trigger from an ordinary tool call.
        """
        mini = self._require()
        try:
            await asyncio.to_thread(mini.enable_motors)
        except Exception as exc:
            raise self._translate(exc) from exc

    async def audio_input_format(self) -> tuple[int, int]:
        mini = self._require()

        def _fmt() -> tuple[int, int]:
            mm = mini.media_manager
            return (mm.get_input_audio_samplerate() or 16000,
                    mm.get_input_channels() or 1)

        return await asyncio.to_thread(_fmt)

    async def clear_input_buffer(self) -> None:
        """Ask the daemon to drop buffered microphone audio.

        This is a daemon REST call, not an SDK method: the backlog lives in the
        daemon's appsink, which caps at 500 buffers (~10s).
        """
        import requests

        def _clear() -> None:
            session = requests.Session()
            session.trust_env = False       # never tunnel a LAN call via a proxy
            session.post(
                f"http://{self.host}:{self.port}/api/media/clear_incoming_audio",
                timeout=5,
            ).raise_for_status()

        try:
            await asyncio.to_thread(_clear)
        except Exception as exc:
            # Not fatal: a stale-but-present recording beats no recording, and
            # the transcript will simply be less reliable.
            logger.warning("could not clear the input buffer: %s", exc)

    async def start_recording(self) -> None:
        mini = self._require()
        try:
            await asyncio.to_thread(mini.media_manager.start_recording)
        except Exception as exc:
            raise self._translate(exc) from exc

    async def get_audio_chunk(self):
        mini = self._require()

        def _grab():
            return mini.media_manager.get_audio_sample()

        try:
            return await asyncio.to_thread(_grab)
        except Exception as exc:
            raise self._translate(exc) from exc

    async def stop_recording(self) -> None:
        mini = self._require()
        try:
            await asyncio.to_thread(mini.media_manager.stop_recording)
        except Exception as exc:
            raise self._translate(exc) from exc

    async def audio_output_format(self) -> tuple[int, int]:
        mini = self._require()

        def _fmt() -> tuple[int, int]:
            mm = mini.media_manager
            return (mm.get_output_audio_samplerate() or 16000,
                    mm.get_output_channels() or 1)

        return await asyncio.to_thread(_fmt)

    async def start_playing(self) -> None:
        mini = self._require()
        try:
            await asyncio.to_thread(mini.media_manager.start_playing)
        except Exception as exc:
            raise self._translate(exc) from exc

    async def push_audio(self, samples) -> None:
        mini = self._require()

        def _push() -> None:
            mini.media_manager.push_audio_sample(samples)

        try:
            await asyncio.to_thread(_push)
        except Exception as exc:
            raise self._translate(exc) from exc

    async def stop_playing(self) -> None:
        mini = self._require()
        try:
            await asyncio.to_thread(mini.media_manager.stop_playing)
        except Exception as exc:
            raise self._translate(exc) from exc

    async def get_frame(self):
        mini = self._require()

        def _grab():
            return mini.media_manager.get_frame()

        try:
            return await asyncio.to_thread(_grab)
        except Exception as exc:
            raise self._translate(exc) from exc

    async def set_target(self, head=None, antennas=None, body_yaw=None) -> None:
        mini = self._require()
        matrix = self._matrix(head)
        ants = list(antennas) if antennas is not None else None

        def _set() -> None:
            mini.set_target(head=matrix, antennas=ants, body_yaw=body_yaw)

        try:
            await asyncio.to_thread(_set)
        except Exception as exc:
            raise self._translate(exc) from exc
