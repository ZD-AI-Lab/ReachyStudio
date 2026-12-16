"""Which cable the camera and microphone actually use.

Found on 2026-09-14 while measuring echo, and invisible to everything else we
reported. The control link and the media link are different connections.
Control goes where it is told. Media is negotiated by WebRTC's ICE, which
offers every interface on both machines and takes a pair that works — so with
the robot's Wi-Fi on the same network as this machine's, the camera and
microphone went over Wi-Fi while the robot sat on a cable:

    robot Wi-Fi on    cable 18 KB/s     Wi-Fi 930 KB/s    microphone lost 19-42%
    robot Wi-Fi off   cable 1101 KB/s   Wi-Fi 2 KB/s      microphone lost 0%

Through all of it the status page showed a single-digit round trip and zero
drops, because both of those measure the control link.

Two questions, answered at two different times:

* `second_path` — before anything connects: does the robot have another
  address this machine can reach? If it does, the media *can* go there. This
  asks the address rather than the daemon's opinion of it: with the radio off,
  the daemon kept reporting its last Wi-Fi address for as long as we watched.

* `MediaPathMeter` — while the console runs: is the interface facing the robot
  actually carrying a video stream? The camera never stops sending, so an
  interface that faces the robot and receives almost nothing means the stream
  went somewhere else.

Both are cross-platform (psutil, sockets), because the Bridge is moving to a
Linux machine.
"""

from __future__ import annotations

import ipaddress
import socket
import time
from dataclasses import dataclass

#: Below this, the interface facing the robot is not carrying the camera.
#: Measured 1101 KB/s with the stream on the cable and 18 KB/s without, so the
#: line sits far from both. A dark, still scene encodes smaller, and even that
#: should not come near it.
CARRYING_KBPS = 150.0

#: A reading this old is not "the camera is running" — the stream may simply
#: have stopped, which is a different fault with its own row on the page.
FRESH_FRAME_MS = 3000


def robot_interface(host: str) -> str | None:
    """The local interface on the same subnet as the robot, if any.

    None when the robot is reached through a router, where "which cable"
    stops being a question this machine can answer.
    """
    import psutil

    try:
        target = ipaddress.ip_address(host)
    except ValueError:
        return None          # a hostname; the check is about addresses
    for name, addrs in psutil.net_if_addrs().items():
        for addr in addrs:
            if addr.family != socket.AF_INET or not addr.netmask:
                continue
            try:
                net = ipaddress.ip_network(f"{addr.address}/{addr.netmask}", strict=False)
            except ValueError:
                continue
            if target in net:
                return name
    return None


def second_path(host: str, reported_wlan_ip: str | None, port: int = 8000,
                timeout_s: float = 1.0) -> str | None:
    """The robot's other address, if this machine can actually reach it.

    Not the daemon's word for it: after the radio was turned off the daemon
    still reported 198.51.100.195, which was no longer answering. So this opens
    a connection. Returns the address when the daemon answers on it, None when
    there is no second address or it cannot be reached.
    """
    if not reported_wlan_ip or reported_wlan_ip == host:
        return None          # one address only: nothing for ICE to choose between
    try:
        with socket.create_connection((reported_wlan_ip, port), timeout=timeout_s):
            return reported_wlan_ip
    except OSError:
        return None


@dataclass(slots=True)
class MediaPathReading:
    interface: str | None
    rx_kbps: float | None
    #: "ok"       — the interface facing the robot is carrying the stream
    #: "elsewhere" — the camera is sending, and it is not arriving on that interface
    #: "unknown"  — not enough to say (first sample, no camera, routed robot)
    verdict: str
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {
            "interface": self.interface,
            "rx_kbps": None if self.rx_kbps is None else round(self.rx_kbps),
            "verdict": self.verdict,
            "detail": self.detail,
        }


class MediaPathMeter:
    """Receive rate on the interface facing the robot, between two calls.

    Stateful rather than sleeping: the status page already polls every few
    seconds, so each poll measures the gap since the last one and nothing
    blocks a request to take a measurement.
    """

    def __init__(self, host: str) -> None:
        self._host = host
        self._last: tuple[float, int] | None = None
        self._interface: str | None = None

    def read(self, camera_age_ms: float | None, *, counters=None,
             now: float | None = None) -> MediaPathReading:
        import psutil

        if self._interface is None:
            self._interface = robot_interface(self._host)
        name = self._interface
        if name is None:
            return MediaPathReading(None, None, "unknown",
                                    "机器人不在本机任何网卡的同一网段，无法判断")

        stats = (counters if counters is not None
                 else psutil.net_io_counters(pernic=True)).get(name)
        if stats is None:
            self._interface = None           # unplugged; look again next time
            return MediaPathReading(name, None, "unknown", f"网卡 {name} 不见了")

        now = time.monotonic() if now is None else now
        previous, self._last = self._last, (now, stats.bytes_recv)
        if previous is None or now - previous[0] < 0.5:
            return MediaPathReading(name, None, "unknown", "第一次采样，下次刷新才有速率")

        rate = max(0, stats.bytes_recv - previous[1]) / (now - previous[0]) / 1024
        if camera_age_ms is None or camera_age_ms > FRESH_FRAME_MS:
            return MediaPathReading(name, rate, "unknown",
                                    "摄像头没在出画面，没法用流量判断")
        if rate < CARRYING_KBPS:
            return MediaPathReading(
                name, rate, "elsewhere",
                f"摄像头在出画面，但连机器人的网卡 {name} 只收到 {rate:.0f} KB/s——"
                f"音视频很可能走了另一张网卡（多半是 Wi-Fi）。"
                f"用网线时把机器人 Wi-Fi 关掉：sudo nmcli radio wifi off",
            )
        return MediaPathReading(name, rate, "ok", f"音视频走 {name}")
