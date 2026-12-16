"""Correlation IDs and structured logging.

Sprint 0 showed that a failure anywhere in the stack (proxy, GStreamer, daemon,
Control-app contention) surfaces as a generic hang or a misleading error.  Every
operation therefore carries a request_id that appears in every log line it
touches, so one grep reconstructs the whole chain.
"""

from __future__ import annotations

import contextvars
import json
import logging
import time
import uuid
from contextlib import contextmanager
from typing import Any, Iterator

_request_id: contextvars.ContextVar[str] = contextvars.ContextVar(
    "reachy_claw_request_id", default="-"
)

logger = logging.getLogger("reachy_claw")


def new_request_id() -> str:
    """REQ-<utc date>-<8 hex>, short enough to paste into a bug report."""
    return f"REQ-{time.strftime('%Y%m%d', time.gmtime())}-{uuid.uuid4().hex[:8]}"


def current_request_id() -> str:
    return _request_id.get()


@contextmanager
def request_context(request_id: str | None = None) -> Iterator[str]:
    rid = request_id or new_request_id()
    token = _request_id.set(rid)
    try:
        yield rid
    finally:
        _request_id.reset(token)


class _RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = _request_id.get()
        # Provider exceptions may include request bodies, headers and replies.
        if isinstance(record.args, tuple):
            record.args = tuple(type(arg).__name__ if isinstance(arg, BaseException)
                                else arg for arg in record.args)
        if record.exc_info:
            error = record.exc_info[0]
            record.msg = record.getMessage() + " (" + getattr(error, "__name__", "error") + ")"
            record.args = ()
            record.exc_info = record.exc_text = None
        return True


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)),
            "level": record.levelname,
            "module": record.name,
            "request_id": getattr(record, "request_id", "-"),
            "event": record.getMessage(),
        }
        for key in ("latency_ms", "status", "motion", "state"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(level: str = "INFO", json_output: bool = False) -> None:
    handler = logging.StreamHandler()
    handler.addFilter(_RequestIdFilter())
    if json_output:
        handler.setFormatter(_JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)-5s %(request_id)s %(name)s: %(message)s",
                datefmt="%H:%M:%S",
            )
        )
    root = logging.getLogger("reachy_claw")
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level.upper())
    root.propagate = False


@contextmanager
def timed(event: str, **fields: Any) -> Iterator[dict[str, Any]]:
    """Log an event with its latency. The yielded dict accepts extra fields."""
    extra: dict[str, Any] = dict(fields)
    t0 = time.perf_counter()
    try:
        yield extra
    finally:
        extra["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        logger.info(event, extra=extra)
