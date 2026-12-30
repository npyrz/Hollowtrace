"""An MCP server: how it is started, and which tools it has."""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hollowtrace import __version__
from hollowtrace.agents.proxy import kill, pipes, start, stop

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
    cwd: str | None = None

    def spec(self) -> dict[str, Any]:
        here = str(Path.cwd())
        env = {"CLAUDE_PROJECT_DIR": here, **self.env}
        return {"command": self.command, "args": [*self.args], "env": env, "cwd": self.cwd or here}


@dataclass(frozen=True, slots=True)
class Tool:
    name: str
    read_only: bool


def read_json(file: Path) -> Any:
    try:
        return json.loads(file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RecursionError):
        raise SetupError(
            f"{file.name} cannot be read", "Repair the file, or give the command after --."
        ) from None


def table(value: Any, name: str) -> dict[str, Any]:
    member = value.get(name) if isinstance(value, dict) else None
    return member if isinstance(member, dict) else {}


def read_server(agent: str, name: str, entry: Any, file: str) -> Server:
    """An entry in the form that most agents use: command, args, env and cwd."""
    command = entry.get("command") if isinstance(entry, dict) else None
    if not isinstance(command, str):
        raise not_a_command(agent, name)
    args, env, cwd = entry.get("args") or [], entry.get("env") or {}, entry.get("cwd")
    if not isinstance(args, list) or not isinstance(env, dict) or not isinstance(cwd, str | None):
        raise unreadable(name)
    return Server(
        name,
        command,
        tuple(map(str, args)),
        {str(key): str(value) for key, value in env.items()},
        file,
        str(Path.cwd() / cwd) if cwd else None,
    )


def not_a_command(agent: str, name: str) -> SetupError:
    return SetupError(
        f"The MCP server {name} is not started by a command",
        f"Only servers that {agent} starts itself can be checked, not those behind a URL.",
    )


def unreadable(name: str) -> SetupError:
    return SetupError(f"The settings of {name} cannot be read", "Repair its args or env.")


def pick(agent: str, name: str, places: Sequence[tuple[Mapping[str, Any], str]]) -> tuple[Any, str]:
    """The entry of a server, and the file it is in. The first place that has it wins."""
    known: set[str] = set()
    for servers, file in places:
        known |= servers.keys()
        if name in servers:
            return servers[name], file
    there = f"Known here: {', '.join(sorted(known))}." if known else "None is configured here."
    raise SetupError(
        f"{agent} has no MCP server called {name} for this folder",
        f"{there} Run this in the root folder of your project, or give the command that starts "
        "the server at the end, as in -- python server.py",
    )


def expand(text: str) -> str:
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


def allowed_tools(tools: Sequence[Tool], chosen: Sequence[str], who: str) -> list[str]:
    """The tools that the model may use: the ones that were named, or those that only read."""
    names = [tool.name for tool in tools]
    has = f"It has: {', '.join(names) or 'none'}."
    if unknown := [name for name in chosen if name not in names]:
        raise SetupError(f"The MCP server has no tool called {', '.join(unknown)}", has)
    if allowed := [*chosen] or [tool.name for tool in tools if tool.read_only]:
        return allowed
    raise SetupError(
        f"The MCP server marks no tool as read-only, so {who} may use none of them",
        f"Name each tool that {who} may really run, with --tool NAME. {has}",
    )


def list_tools(server: Server, timeout: float = 60) -> list[Tool]:
    """Start the server once, ask for its tools and stop it."""
    entries = discover(server, timeout)
    return [Tool(t["name"], table(t, "annotations").get("readOnlyHint") is True) for t in entries]


def discover(
    server: Server, timeout: float, *, inspect_catalog: bool = False
) -> list[dict[str, Any]]:
    """Return all tool definitions without invoking any tool."""
    failed = SetupError(
        f"The MCP server {server.name} did not start or did not list its tools",
        "Run its command by itself. It should wait for input, and print only MCP messages.",
    )
    try:
        process = start(
            server.spec(),
            start_new_session=True,
            stderr=subprocess.DEVNULL if inspect_catalog else None,
        )
    except (OSError, ValueError):
        raise failed from None
    late = threading.Timer(timeout, kill, (process,), {"group": True})
    deadline = time.monotonic() + timeout
    late.start()
    try:
        hello = {
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": {"name": "hollowtrace", "version": __version__},
        }
        initialized = _ask(process, 1, "initialize", hello)
        _send(process, {"jsonrpc": "2.0", "method": "notifications/initialized"})
        if inspect_catalog and not isinstance(
            table(initialized, "capabilities").get("tools"), dict
        ):
            raise SetupError(
                "The server did not advertise tools.",
                "Use a tool server that declares tools in its initialize response.",
            )
        tools: list[dict[str, Any]] = []
        seen: set[str] = set()
        page: dict[str, Any] = {}
        number = 2
        while True:
            answer = _ask(process, number, "tools/list", page)
            if not isinstance(answer["tools"], list):
                raise failed
            for tool in answer["tools"]:
                if not isinstance(tool, dict) or not isinstance(tool.get("name"), str):
                    raise failed
                tools.append(tool)
            cursor = answer.get("nextCursor")
            if cursor is None:
                return tools
            if not isinstance(cursor, str) or cursor in seen:
                raise failed
            seen.add(cursor)
            page, number = {"cursor": cursor}, number + 1
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        if inspect_catalog and time.monotonic() >= deadline:
            raise SetupError(
                f"MCP discovery exceeded {timeout} seconds.",
                "Check server startup and tool listing, or increase --timeout.",
            ) from None
        raise failed from None
    finally:
        late.cancel()
        stop(process, group=True)
        if process.stdout is not None:
            process.stdout.close()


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
            if (
                message.get("jsonrpc") != "2.0"
                or "error" in message
                or not isinstance(result, dict)
            ):
                raise ValueError("invalid MCP response")
            return result
    raise ValueError("the server ended")
