"""A brain that never leaves the machine, for tests and for a dry run."""

from __future__ import annotations

from .base import Reply, Turn


class FakeBrain:
    name = "fake"

    def __init__(self, reply: Reply | None = None) -> None:
        self._reply = reply
        self.asked: list[str] = []

    async def respond(
        self, heard: str, history: list[Turn], observations: list[str] = (),
    ) -> Reply:
        self.asked.append(heard)
        if self._reply is not None:
            return self._reply
        if any(word in heard for word in ("再见", "拜拜", "不聊了")):
            return Reply(text="好，那我先待着。", emotion="neutral", farewell=True)
        return Reply(
            text=f"你说的是「{heard}」，我听见了。",
            emotion="happy", actions=["nod"],
        )

    async def aclose(self) -> None:
        return None
