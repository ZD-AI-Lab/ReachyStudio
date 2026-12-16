"""Shared fixtures: an in-memory MCP client wired to a real server.

mcp 2.x dropped the ``create_connected_server_and_client_session`` helper, so
this rebuilds it from the memory streams. Tests then exercise the server the
way any client would, over the actual protocol.
"""

from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import anyio
from mcp.client.session import ClientSession
from mcp.shared.memory import create_client_server_memory_streams


@asynccontextmanager
async def connected_client(server: Any) -> AsyncIterator[ClientSession]:
    lowlevel = server._lowlevel_server
    async with create_client_server_memory_streams() as (
        (client_read, client_write),
        (server_read, server_write),
    ):
        async with anyio.create_task_group() as tg:

            async def _serve() -> None:
                await lowlevel.run(
                    server_read,
                    server_write,
                    lowlevel.create_initialization_options(),
                    raise_exceptions=True,
                )

            tg.start_soon(_serve)
            async with ClientSession(client_read, client_write) as session:
                await session.initialize()
                yield session
            tg.cancel_scope.cancel()
