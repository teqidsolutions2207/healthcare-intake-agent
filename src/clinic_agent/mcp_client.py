"""Connects the agent to the MCP server and turns MCP tools into plain Python calls."""

from __future__ import annotations

import json
import os
import sys
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from mcp import Client
from mcp.client.stdio import StdioServerParameters

from .config import PROJECT_ROOT


class ClinicTools:
    """A thin wrapper over an MCP ``Client``: list tool schemas, call a tool, get a dict back."""

    def __init__(self, client: Client) -> None:
        self._client = client
        self._schemas: list[dict] | None = None

    async def schemas(self) -> list[dict]:
        if self._schemas is None:
            result = await self._client.list_tools()
            self._schemas = [
                {"name": t.name, "description": t.description or "", "input_schema": t.input_schema}
                for t in result.tools
            ]
        return self._schemas

    async def call(self, name: str, arguments: dict[str, Any]) -> dict:
        result = await self._client.call_tool(name, arguments)
        text = "".join(getattr(c, "text", "") for c in result.content)
        if result.is_error:
            return {"ok": False, "error": text or "Tool error"}
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"ok": True, "result": text}


@asynccontextmanager
async def connect(mode: str = "stdio", server: Any = None) -> AsyncIterator[ClinicTools]:
    """Open a connection to the clinic MCP server.

    mode="stdio"      launch ``python -m clinic_agent.mcp_server`` as a subprocess (a real MCP boundary)
    mode="inprocess"  connect to a server object in the same process (fast, used by tests)
    """
    if mode == "inprocess":
        if server is None:
            from .mcp_server import build_server
            server = build_server()
        target: Any = server
    else:
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(PROJECT_ROOT / "src"), env.get("PYTHONPATH")]))
        target = StdioServerParameters(command=sys.executable, args=["-m", "clinic_agent.mcp_server"],
                                       env=env, cwd=str(PROJECT_ROOT))
    async with Client(target) as client:
        yield ClinicTools(client)
