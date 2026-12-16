"""Finding the Rust GStreamer plugins the SDK needs on Linux.

`webrtcsrc`, the element the SDK builds its media pipeline around, lives in
gst-plugins-rs — not in the C plugin sets a distribution installs by default.
macOS gets it from the SDK's own gstreamer-bundle. Linux is expected to have
it from the distribution, and Ubuntu 24.04 ships no such package.

Without it the daemon connects, the robot reports itself healthy, and every
connection dies in the media step with a message about the robot's signalling
server — pointing at the robot for a plugin missing on this machine.

The robot carries a build for its own architecture under /opt/gst-plugins-rs,
which is the same architecture as the DGX Spark; copying it over works, and
keeps working across a GStreamer minor version (built for 1.26, loads on
1.24). What does not survive is the operator remembering to export
GST_PLUGIN_PATH: a console started from another shell, or from systemd, fails
exactly as before. So the Bridge points at the plugins itself, for its own
process, before anything initialises GStreamer.
"""

from __future__ import annotations

import os
import platform
from collections.abc import Iterable
from pathlib import Path

_VAR = "GST_PLUGIN_PATH"
_PLUGIN = "libgstrswebrtc.so"       # the one element the media pipeline needs


def needed_here() -> bool:
    """Only Linux looks for these; macOS has them inside the SDK's bundle."""
    return platform.system() == "Linux"


def search_path() -> list[Path]:
    """Where a copy of gst-plugins-rs plausibly sits, most local first."""
    arch = platform.machine()
    return [
        Path.home() / "gst-plugins-rs" / "gstreamer-1.0",
        Path(f"/opt/gst-plugins-rs/lib/{arch}-linux-gnu/gstreamer-1.0"),
        Path(f"/usr/local/lib/{arch}-linux-gnu/gstreamer-1.0"),
        Path(f"/usr/lib/{arch}-linux-gnu/gstreamer-1.0"),
    ]


def _holds_plugin(directory: Path) -> bool:
    return (directory / _PLUGIN).is_file()


def ensure_rust_plugins(search: Iterable[Path] | None = None) -> Path | None:
    """Add the Rust plugins to GST_PLUGIN_PATH. Returns the directory added.

    Returns None when nothing had to change: not Linux, the environment
    already points at them, or no copy was found on this machine.
    """
    if not needed_here():
        return None
    entries = [e for e in os.environ.get(_VAR, "").split(os.pathsep) if e]
    if any(_holds_plugin(Path(e)) for e in entries):
        return None
    for directory in search if search is not None else search_path():
        if _holds_plugin(directory):
            os.environ[_VAR] = os.pathsep.join([*entries, str(directory)])
            return directory
    return None
