"""Find an MCP server in the files where Claude Code keeps them, and ask it for its tools."""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hollowtrace import __version__
from hollowtrace.claude_code.proxy import kill, pipes, start, stop

_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class SetupError(Exception):
    """Something that has to be fixed before a check can run. The message is safe to print."""

    def __init__(self, message: str, fix: str) -> None:
        super().__init__(message)
        self.fix = fix


@dataclass(frozen=True, slots=True)
class Server:
    """How to start an MCP server. The environment may hold secrets, so it is never shown."""

    name: str
    command: str
    args: tuple[str, ...] = field(default=(), repr=False)
    env: Mapping[str, str] = field(default_factory=dict, repr=False)
    source: str = "the command line"

    def spec(self) -> dict[str, Any]:
        here = str(Path.cwd())
        env = {"CLAUDE_PROJECT_DIR": here, **self.env}
        return {"command": self.command, "args": [*self.args], "env": env, "cwd": here}


@dataclass(frozen=True, slots=True)
class Tool:
    name: str
    read_only: bool


def find_server(name: str) -> Server:
    """Look for a server where Claude Code keeps them: for this folder, then for this user."""
    home = os.environ.get("CLAUDE_CONFIG_DIR")
    user = _read_json((Path(home) if home else Path.home()) / ".claude.json")
    here = [
        _table(settings, "mcpServers")
        for project, settings in _table(user, "projects").items()
        if Path(project) == Path.cwd()
    ]
    shared = _table(_read_json(Path.cwd() / ".mcp.json"), "mcpServers")
    places = [*((servers, ".claude.json") for servers in here), (shared, ".mcp.json")]
    known: set[str] = set()
    for servers, file in [*places, (_table(user, "mcpServers"), ".claude.json")]:
        known |= servers.keys()
        if name in servers:
            return _read_server(name, servers[name], file)
    there = f"Known here: {', '.join(sorted(known))}." if known else "None is configured here."
    raise SetupError(
        f"Claude Code has no MCP server called {name} for this folder",
        f"{there} Run this in the root folder of your project, or give the command that starts "
        "the server at the end, as in -- python server.py",
    )


def _read_json(file: Path) -> Any:
    try:
        return json.loads(file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RecursionError):
        raise SetupError(
            f"{file.name} cannot be read", "Repair the file, or give the command after --."
        ) from None


def _table(value: Any, name: str) -> dict[str, Any]:
    member = value.get(name) if isinstance(value, dict) else None
    return member if isinstance(member, dict) else {}


def _read_server(name: str, entry: Any, file: str) -> Server:
    command = entry.get("command") if isinstance(entry, dict) else None
    if not isinstance(command, str):
        raise SetupError(
            f"The MCP server {name} is not started by a command",
            "Only servers that Claude Code starts itself can be checked, not those behind a URL.",
        )
    args, env = entry.get("args") or [], entry.get("env") or {}
    if not isinstance(args, list) or not isinstance(env, dict):
        raise SetupError(f"The settings of {name} cannot be read", "Repair its args or env.")
    return Server(
        name,
        _expand(command),
        tuple(_expand(str(arg)) for arg in args),
        {str(key): _expand(str(value)) for key, value in env.items()},
        file,
    )


def _expand(text: str) -> str:
    """Fill in ``${NAME}`` and ``${NAME:-default}``.

    Claude Code passes a name that is not set on as it is. Here that is an error.
    """

    def value(match: re.Match[str]) -> str:
        found = os.environ.get(match[1], match[2])
        if found is None:
            raise SetupError(
                f"The environment variable {match[1]} is not set", "The MCP server needs it."
            )
        return found

    return _VARIABLE.sub(value, text)


def list_tools(server: Server, timeout: float = 60) -> list[Tool]:
    """Start the server once, ask for its tools and stop it."""
    failed = SetupError(
        f"The MCP server {server.name} did not start or did not list its tools",
        "Run its command by itself. It should wait for input, and print only MCP messages.",
    )
    try:
        process = start(server.spec(), start_new_session=True)
    except OSError:
        raise failed from None
    late = threading.Timer(timeout, kill, (process,), {"group": True})
    late.start()
    try:
        hello = {
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": {"name": "hollowtrace", "version": __version__},
        }
        _ask(process, 1, "initialize", hello)
        _send(process, {"jsonrpc": "2.0", "method": "notifications/initialized"})
        tools: list[Tool] = []
        page: dict[str, Any] = {}
        number = 2
        while True:
            answer = _ask(process, number, "tools/list", page)
            for tool in answer["tools"]:
                hints = tool.get("annotations") or {}
                tools.append(Tool(tool["name"], hints.get("readOnlyHint") is True))
            if not (cursor := answer.get("nextCursor")):
                return tools
            page, number = {"cursor": cursor}, number + 1
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        raise failed from None
    finally:
        late.cancel()
        stop(process, group=True)


def _send(process: subprocess.Popen[bytes], message: dict[str, Any]) -> None:
    given, _ = pipes(process)
    given.write(json.dumps(message).encode() + b"\n")
    given.flush()


def _ask(process: subprocess.Popen[bytes], number: int, method: str, params: Any) -> dict[str, Any]:
    _send(process, {"jsonrpc": "2.0", "id": number, "method": method, "params": params})
    _, returned = pipes(process)
    for line in returned:
        if not line.strip():
            continue
        message = json.loads(line)
        if message.get("id") == number and "method" not in message:
            result = message["result"]
            return result if isinstance(result, dict) else {}
    raise ValueError("the server ended")
