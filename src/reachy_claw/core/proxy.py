"""Keeping the robot out of the local HTTP proxy.

The single most expensive trap this project has hit. With HTTP_PROXY set —
normal on this machine — and NO_PROXY not covering the robot, `websockets`
tunnels the daemon connection through 127.0.0.1 and the proxy's refusal
arrives as an ordinary connection failure, pointing nowhere near the cause.

Python reads these environment variables; it does not read the macOS system
proxy exception list, so a machine that browses the LAN fine still fails here.

Telling the operator to export the variable worked only for the shell that
read the instructions: the console launched from a different shell, or from a
launch agent, failed exactly the same way. So the Bridge exempts the robot
itself, for its own process only, before anything reads the value.
"""

from __future__ import annotations

import os

_VARS = ("NO_PROXY", "no_proxy")      # websockets reads the lowercase one


def proxy_in_environment() -> str | None:
    return (
        os.environ.get("HTTP_PROXY")
        or os.environ.get("http_proxy")
        or os.environ.get("ALL_PROXY")
    )


def exempt_host(host: str) -> list[str]:
    """Add `host` to NO_PROXY/no_proxy. Returns the variables changed."""
    changed = []
    for name in _VARS:
        entries = [e.strip() for e in os.environ.get(name, "").split(",") if e.strip()]
        if host not in entries:
            entries.append(host)
            os.environ[name] = ",".join(entries)
            changed.append(name)
    return changed
