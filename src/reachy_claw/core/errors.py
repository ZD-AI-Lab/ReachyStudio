"""Error taxonomy and the common result envelope.

Every tool the Bridge exposes returns the same envelope shape so the agent can
recover from failures instead of guessing.  Tool-specific data lives under
``data``; the envelope itself never changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class ErrorCode(StrEnum):
    """Stable error codes. These are part of the tool contract — do not rename."""

    ROBOT_UNREACHABLE = "ROBOT_UNREACHABLE"
    ROBOT_BUSY = "ROBOT_BUSY"          # another client (Control app, HF app) holds it
    NOT_CONNECTED = "NOT_CONNECTED"
    ROBOT_NOT_READY = "ROBOT_NOT_READY"
    PREFLIGHT_FAILED = "PREFLIGHT_FAILED"
    MOTION_TIMEOUT = "MOTION_TIMEOUT"
    MOTION_CANCELLED = "MOTION_CANCELLED"
    CAMERA_UNAVAILABLE = "CAMERA_UNAVAILABLE"
    INVALID_ARGUMENT = "INVALID_ARGUMENT"
    INTERNAL = "INTERNAL"


@dataclass(slots=True)
class ErrorInfo:
    code: ErrorCode
    message: str
    remedy: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"code": str(self.code), "message": self.message}
        if self.remedy:
            d["remedy"] = self.remedy
        return d


@dataclass(slots=True)
class Result:
    """Common envelope + tool-specific payload."""

    ok: bool
    request_id: str
    state: str
    data: dict[str, Any] = field(default_factory=dict)
    error: ErrorInfo | None = None

    @classmethod
    def success(cls, request_id: str, state: str, **data: Any) -> Result:
        return cls(ok=True, request_id=request_id, state=state, data=data)

    @classmethod
    def failure(
        cls,
        request_id: str,
        state: str,
        code: ErrorCode,
        message: str,
        remedy: str | None = None,
    ) -> Result:
        return cls(
            ok=False,
            request_id=request_id,
            state=state,
            error=ErrorInfo(code=code, message=message, remedy=remedy),
        )

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "ok": self.ok,
            "request_id": self.request_id,
            "state": self.state,
        }
        if self.data:
            d["data"] = self.data
        if self.error:
            d["error"] = self.error.to_dict()
        return d


class BridgeError(Exception):
    """Base for errors that carry an ErrorCode up to the tool boundary."""

    code: ErrorCode = ErrorCode.INTERNAL

    def __init__(self, message: str, remedy: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.remedy = remedy

    def to_info(self) -> ErrorInfo:
        return ErrorInfo(code=self.code, message=self.message, remedy=self.remedy)


class RobotUnreachable(BridgeError):
    code = ErrorCode.ROBOT_UNREACHABLE


class RobotBusy(BridgeError):
    code = ErrorCode.ROBOT_BUSY


class NotConnected(BridgeError):
    code = ErrorCode.NOT_CONNECTED


class PreflightFailed(BridgeError):
    code = ErrorCode.PREFLIGHT_FAILED


class MotionTimeout(BridgeError):
    code = ErrorCode.MOTION_TIMEOUT


class MotionCancelled(BridgeError):
    code = ErrorCode.MOTION_CANCELLED


class InvalidArgument(BridgeError):
    code = ErrorCode.INVALID_ARGUMENT


class CameraUnavailable(BridgeError):
    code = ErrorCode.CAMERA_UNAVAILABLE
