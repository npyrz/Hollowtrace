"""``hollowtrace opencode``: ask OpenCode a question, and check what its model received.

A small plugin writes down the requests that OpenCode sends to the model, and which calls it made.
"""

from __future__ import annotations

import base64
import contextlib
import gzip
import json
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hollowtrace.agents.common import (
    TRACE,
    Agent,
    Answer,
    Call,
    check_names,
    failed,
    find_program,
    json_lines,
    lost_track,
    pair,
    plain,
    read_calls,
    read_lines,
    result,
    run,
    through_proxy,
    with_two_versions,
    without_id,
    workspace,
)
from hollowtrace.agents.servers import (
    Server,
    SetupError,
    not_a_command,
    pick,
    read_server,
    table,
    unreadable,
)
from hollowtrace.contextloss.trace import Event
from hollowtrace.report import Note

_UPDATE = "Update OpenCode. This was tested with version 2.6.7, and needs version 2."
_VARIABLE = re.compile(r"\{env:([^}]+)\}")
# Comments and trailing commas are allowed in its settings, but not inside a string.
_JSONC = re.compile(
    r'("(?:\\.|[^"\\])*")|//[^\n]*|/\*.*?\*/|,(?=(?:\s|//[^\n]*|/\*.*?\*/)*[}\]])', re.S
)

# Bodies are written as bytes, because they can be compressed.
_PLUGIN = """
import { appendFileSync } from "node:fs"

const log = (entry) => appendFileSync(LOG_FILE, JSON.stringify(entry) + "\\n")

export default {
  id: "hollowtrace",
  async setup(ctx) {
    ctx.session.hook("http.request", async (event) => {
      if (event.kind !== "primary") return
      const body = Buffer.from(await event.request.clone().arrayBuffer()).toString("base64")
      const encoding = event.request.headers.get("content-encoding")
      log({ session: event.sessionID, request: body, encoding })
    })
    ctx.session.hook("experimental.ws.send", (event) => {
      if (event.kind !== "primary") return
      const body = Buffer.from(event.frame).toString("base64")
      log({ session: event.sessionID, request: body, encoding: null })
    })
    ctx.tool.hook("execute.after", (event) => {
      const failed = event.status === "error"
      log({ call: event.id, tool: event.tool, input: event.input, failed })
    })
  },
}
"""


def find_server(name: str) -> Server:
    """Look for a server where OpenCode keeps them: in this folder, then for this user."""
    home = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "opencode"
    files = [
        folder / file
        for folder in (Path.cwd() / ".opencode", Path.cwd(), home)
        for file in ("opencode.jsonc", "opencode.json")
    ]
    places = []
    for file in files:
        servers = table(_read_settings(file), "mcp")
        # Version 1 had the servers directly in "mcp".
        places.append((table(servers, "servers") or servers, file.name))
    entry, source = pick("OpenCode", name, places)
    command = entry.get("command") if isinstance(entry, dict) else None
    if not isinstance(command, list) or not command:
        raise not_a_command("OpenCode", name)
    if "{file:" in json.dumps(entry):
        raise SetupError(
            f"The settings of {name} take a value from a file",
            "Give the command that starts the server at the end, after --.",
        )
    if not isinstance(entry.get("environment") or {}, dict):
        raise unreadable(name)
    program, *args = (_expand(str(part)) for part in command)
    env = {key: _expand(str(value)) for key, value in (entry.get("environment") or {}).items()}
    same = {"command": program, "args": args, "env": env, "cwd": entry.get("cwd")}
    return read_server("OpenCode", name, same, source)


def _read_settings(file: Path) -> Any:
    try:
        text = file.read_text(encoding="utf-8-sig")
        return json.loads(_JSONC.sub(lambda match: match[1] or "", text))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RecursionError):
        raise SetupError(
            f"{file.name} cannot be read", "Repair the file, or give the command after --."
        ) from None


def _expand(text: str) -> str:
    # A name that is not set becomes an empty text, as in OpenCode.
    return _VARIABLE.sub(lambda match: os.environ.get(match[1], ""), text)


def ask(
    question: str,
    server: Server,
    tools: Sequence[str],
    *,
    model: str | None = None,
    timeout: float = 300,
    show_errors: bool = False,
) -> Answer:
    """Run OpenCode once and read what it did. The session is deleted after that."""
    check_names(model, tools)
    opencode = find_program(AGENT)
    with workspace() as folder:
        work = _prepare(folder, server, tools)
        command = [opencode, "run", "--standalone", "--format", "json", "--archived"]
        command += ["--agent", "hollowtrace", *(["--model", model] if model else [])]
        try:
            code, output, errors = run(
                command,
                AGENT.title,
                given=question,
                timeout=timeout,
                show_errors=show_errors,
                cwd=work,
            )
        finally:
            _forget(opencode, folder, work)
        events = json_lines(output)
        problems = [event.get("error") for event in events if event.get("type") == "error"]
        if problems or code != 0:
            first = problems[0] if problems else None
            message = first.get("message") if isinstance(first, dict) else None
            problem = failed(AGENT, message or errors or output)
            if isinstance(first, dict) and first.get("type") == "provider.free-limit":
                raise SetupError(
                    "OpenCode refused to use one of its free models",
                    "Its free models refuse an agent whose other tools are off, as this command "
                    "has it, and say that the limit is reached. Name a model of a provider that "
                    "you connected with --model.",
                )
            raise problem
        parts = [event.get("part") for event in events if event.get("type") == "text"]
        text = "".join(str(part.get("text", "")) for part in parts if isinstance(part, dict))
        return _read(folder, plain(server.name), text)


def _prepare(folder: Path, server: Server, tools: Sequence[str]) -> Path:
    """A project of its own, so that nothing is written into the project of the user."""
    work = folder / "work"
    plugins = work / ".opencode" / "plugins"
    plugins.mkdir(parents=True)
    plugin = _PLUGIN.replace("LOG_FILE", json.dumps(str(folder / "opencode.jsonl")))
    (plugins / "hollowtrace.js").write_text(plugin, encoding="utf-8")
    name = plain(server.name)
    allowed = [f"{name}_{plain(tool)}" for tool in tools]
    settings = {
        "mcp": {
            "servers": {
                name: {
                    "type": "local",
                    "command": through_proxy(folder, server, tools),
                    # Otherwise the model calls the tool in a script, and reads what that prints.
                    "codemode": False,
                }
            }
        },
        # Rules of an agent count more than those in the settings of the user.
        "agents": {
            "hollowtrace": {
                "description": "Runs a check",
                "mode": "primary",
                "permissions": [
                    {"action": "*", "resource": "*", "effect": "deny"},
                    *({"action": tool, "resource": "*", "effect": "allow"} for tool in allowed),
                ],
            }
        },
    }
    (work / "opencode.json").write_text(json.dumps(settings), encoding="utf-8")
    return work


def _forget(opencode: str, folder: Path, work: Path) -> None:
    """Delete the session of this run. OpenCode has no option to save none."""
    # The log can end in the middle of a line, if OpenCode was stopped.
    with contextlib.suppress(OSError, ValueError, SetupError):
        log = json_lines((folder / "opencode.jsonl").read_text(encoding="utf-8"))
        for session in {entry["session"] for entry in log if "session" in entry}:
            if re.fullmatch(r"ses_[A-Za-z0-9]+", session):
                command = [opencode, "session", "delete", session, "--standalone"]
                run(command, AGENT.title, given="", timeout=30, show_errors=False, cwd=work)


def _read(folder: Path, name: str, text: str) -> Answer:
    """Put what happened in order: a request, the tools that ran, the next request."""
    calls = read_calls(folder)
    events: list[Event] = []
    try:
        log = read_lines(folder / "opencode.jsonl")
        # The model knows a tool as server_tool.
        names = {f"{name}_{plain(call.tool)}": call.tool for call in calls}
        made = [entry for entry in log if entry.get("tool") in names]
        pairs = pair(calls, [(one["call"], names[one["tool"]], one["input"]) for one in made])
        for entry in log:
            if "request" in entry:
                events.append(Event("request", TRACE, payload=json.dumps(_body(entry))))
            elif call := pairs.get(entry.get("call")):
                events.append(_result(entry, call))
    except (ValueError, KeyError, TypeError, AttributeError, OSError, EOFError):
        raise SetupError("OpenCode wrote a model request that cannot be read", _UPDATE) from None
    if not any(event.kind == "request" for event in events):
        raise SetupError("OpenCode did not write its model requests", _UPDATE)
    events += without_id(calls, pairs, "OpenCode did not say which call it belongs to")
    return Answer(text, tuple(events), two_versions=with_two_versions(calls))


def _result(entry: dict[str, Any], call: Call) -> Event:
    event = result(entry["call"], call, text_first=True)
    if entry["failed"] and event.kind != "call_failed":
        return lost_track(entry["call"], call, "OpenCode reported an error for this call")
    return event


def _body(entry: dict[str, Any]) -> Any:
    body = base64.b64decode(entry["request"])
    if entry["encoding"] == "gzip":
        body = gzip.decompress(body)
    return json.loads(body)


AGENT = Agent(
    title="OpenCode",
    name="the model",
    program="opencode",
    find_server=find_server,
    ask=ask,
    where="opencode.json in this folder or in your OpenCode settings",
    half="text",
    cuts_middle=True,
    too_large="If the result is large, OpenCode cuts the middle out. Return fewer rows or fields "
    "for each call, or raise tool_output.max_bytes and max_lines in its settings.",
    note=Note(
        "direct-tool-calls",
        "The model called the tools directly. By default, OpenCode lets it call them in a script, "
        "and then the model reads what the script prints",
    ),
)
