"""Finding the robot on whatever it is plugged into.

There is no USB connection mode: over a cable the robot is still a network
device, on a different subnet, reached the same way. So the question is not
"how do I connect by USB" but "what address did it get this time", and that
is a question a person should not have to answer from memory.

The search is deliberately narrow. It looks at the machine's own IPv4
addresses, takes the /24 around each one, and asks every address on it for the
daemon's status endpoint — a single request to a single port, on networks this
machine is already a member of. mDNS is tried too, and usually fails here:
this network does not carry it, which is why the robot has been addressed by
IP all along.

Confirmation is the daemon answering, not a port being open. Something else
listening on 8000 is not a robot, and reporting one that is not there would be
worse than finding nothing.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import socket
import time
from dataclasses import dataclass

logger = logging.getLogger("reachy_claw.discover")

DAEMON_PORT = 8000
#: A whole /24 at once. Each probe is one short TCP connect, so the wall time
#: is the timeout rather than the sum of them.
_CONCURRENCY = 128


@dataclass(slots=True)
class Found:
    host: str
    port: int
    version: str | None
    robot_name: str | None
    round_trip_ms: float
    via: str

    def to_dict(self) -> dict[str, object]:
        return {
            "host": self.host, "port": self.port, "version": self.version,
            "robot_name": self.robot_name,
            "round_trip_ms": round(self.round_trip_ms), "via": self.via,
        }


def local_networks() -> list[tuple[str, ipaddress.IPv4Network]]:
    """The /24 around each of this machine's own IPv4 addresses."""
    import subprocess

    found: list[tuple[str, ipaddress.IPv4Network]] = []
    try:
        output = subprocess.run(
            ["ifconfig"], capture_output=True, text=True, timeout=5
        ).stdout
    except Exception as exc:                    # pragma: no cover - platform
        logger.warning("could not list interfaces: %s", exc)
        return found

    interface = ""
    for line in output.splitlines():
        if line and not line[0].isspace():
            interface = line.split(":")[0]
        stripped = line.strip()
        if not stripped.startswith("inet "):
            continue
        address = stripped.split()[1]
        try:
            ip = ipaddress.IPv4Address(address)
        except ValueError:
            continue
        if ip.is_loopback:
            continue
        network = ipaddress.IPv4Network(f"{ip}/24", strict=False)
        if (interface, network) not in found:
            found.append((interface, network))
    return found


async def _reachable(host: str, timeout_s: float) -> bool:
    """Is anything listening? One short TCP connect, nothing sent."""
    try:
        _, writer = await asyncio.wait_for(
            asyncio.open_connection(host, DAEMON_PORT), timeout_s
        )
    except Exception:
        return False
    writer.close()
    try:
        await writer.wait_closed()
    except Exception:
        pass
    return True


async def _identify(host: str, via: str, timeout_s: float) -> Found | None:
    """Confirm it is a daemon by asking it, not by the port being open."""
    import httpx

    started = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=timeout_s, trust_env=False) as client:
            response = await client.get(
                f"http://{host}:{DAEMON_PORT}/api/daemon/status"
            )
            if response.status_code != 200:
                return None
            body = response.json()
    except Exception:
        return None
    if not isinstance(body, dict) or "version" not in body:
        return None
    return Found(
        host=host, port=DAEMON_PORT,
        version=str(body.get("version") or ""),
        robot_name=body.get("robot_name"),
        round_trip_ms=(time.perf_counter() - started) * 1000,
        via=via,
    )


async def find_robots(*, connect_timeout_s: float = 0.8,
                      http_timeout_s: float = 4.0,
                      known: str = "") -> list[Found]:
    """Every daemon this machine can reach, nearest first.

    The timeouts are generous on purpose. A tight one is fine on a good link
    and finds nothing on a bad one — which is exactly when somebody is looking
    for the robot, and "not found" would send them hunting for a fault that is
    not there. Measured on the wireless here, a single round trip has reached
    1.3 seconds.
    """
    candidates: list[tuple[str, str]] = []
    seen: set[str] = set()

    # The address already configured, first: it is the most likely answer, and
    # asking it costs one request whether or not the scan then finds it again.
    if known:
        seen.add(known)
        candidates.append((known, "当前配置"))

    # mDNS first: when it works it is instant, and it is the name the SDK
    # defaults to. On this network it does not, which is why the robot has
    # been addressed by IP from the beginning.
    for name in ("reachy-mini.local", "reachy_mini.local"):
        try:
            address = await asyncio.to_thread(socket.gethostbyname, name)
        except Exception:
            continue
        if address not in seen:
            seen.add(address)
            candidates.append((address, f"mDNS {name}"))

    for interface, network in local_networks():
        for ip in network.hosts():
            host = str(ip)
            if host in seen:
                continue
            seen.add(host)
            candidates.append((host, interface))

    logger.info("scanning %d addresses", len(candidates))
    gate = asyncio.Semaphore(_CONCURRENCY)

    async def probe(host: str, via: str) -> Found | None:
        async with gate:
            if not await _reachable(host, connect_timeout_s):
                return None
        # Something is listening. Whether it is a robot is a separate
        # question, and one worth asking before reporting a find.
        return await _identify(host, via, http_timeout_s)

    results = await asyncio.gather(
        *(probe(host, via) for host, via in candidates), return_exceptions=True
    )
    robots = [r for r in results if isinstance(r, Found)]
    robots.sort(key=lambda r: r.round_trip_ms)
    logger.info("found %d robot(s)", len(robots))
    return robots
