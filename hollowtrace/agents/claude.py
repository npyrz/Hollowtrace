"""``hollowtrace claude``: ask Claude Code a question, and check what its model received.

It runs the ``claude`` command that is installed here, with the login it has. A proxy notes what
the MCP server returned, Claude Code writes down its model requests, and ContextLoss compares them.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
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
    plain,
    read_calls,
    read_lines,
    result,
    run,
    through_proxy,
    with_two_versions,
    workspace,
)
from hollowtrace.agents.servers import (
    Server,
    SetupError,
    expand,
    pick,
    read_json,
    read_server,
    table,
)
from hollowtrace.contextloss.trace import Event

_UPDATE = "Update Claude Code. This was tested with version 2.1.358."
# Set by a running Claude Code for its own children. A new one should not take itself for a child.
_SESSION = ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT", "CLAUDE_CODE_SESSION_ID")


def find_server(name: str) -> Server:
    """Look for a server where Claude Code keeps them: for this folder, then for this user."""
    home = os.environ.get("CLAUDE_CONFIG_DIR")
    user = read_json((Path(home) if home else Path.home()) / ".claude.json")
    places = [
        (table(settings, "mcpServers"), ".claude.json")
        for project, settings in table(user, "projects").items()
        if Path(project) == Path.cwd()
    ]
    places.append((table(read_json(Path.cwd() / ".mcp.json"), "mcpServers"), ".mcp.json"))
    places.append((table(user, "mcpServers"), ".claude.json"))
    entry, file = pick("Claude Code", name, places)
    found = read_server("Claude Code", name, entry, file)
    return Server(
        name,
        expand(found.command),
        tuple(map(expand, found.args)),
        {key: expand(value) for key, value in found.env.items()},
        file,
    )


def ask(
    question: str,
    server: Server,
    tools: Sequence[str],
    *,
    model: str | None = None,
    timeout: float = 300,
    show_errors: bool = False,
) -> Answer:
    """Run Claude Code once and read what it did. The files that it wrote are deleted after that."""
    check_names(model)
    claude = find_program(AGENT)
    with workspace() as folder:
        # In the user's folder, because Claude Code tells the server which folder it runs in.
        code, output, errors = run(
            _command(claude, folder, server, tools, model or "haiku"),
            AGENT.title,
            given=question,
            timeout=timeout,
            show_errors=show_errors,
            env=_environment(folder),
        )
        try:
            answer = json.loads(output)
        except (ValueError, RecursionError):
            answer = None
        if not isinstance(answer, dict) or answer.get("is_error") or code != 0:
            said = answer.get("result") if isinstance(answer, dict) else output or errors
            raise failed(AGENT, said)
        return _read(folder, _prefix(server), answer)


def _command(
    claude: str, folder: Path, server: Server, tools: Sequence[str], model: str
) -> list[str]:
    command, *args = through_proxy(folder, server)
    config = folder / "mcp.json"
    servers = {plain(server.name): {"command": command, "args": args}}
    config.write_text(json.dumps({"mcpServers": servers}), "utf-8")
    allowed = ",".join(_prefix(server) + plain(tool) for tool in tools)
    return [
        *(claude, "-p", "--output-format", "json", "--model", model, "--no-session-persistence"),
        "--no-chrome",  # the browser of the user, which --tools does not cover
        *("--mcp-config", str(config), "--strict-mcp-config", "--allowedTools", allowed),
        # None of its own tools and none of the user's settings, so that nothing else can happen.
        *("--tools", "", "--setting-sources", ""),
    ]


def _environment(folder: Path) -> dict[str, str]:
    environment = {name: value for name, value in os.environ.items() if name not in _SESSION}
    return environment | {
        "CLAUDE_CODE_ENABLE_TELEMETRY": "1",
        # Nothing is sent to a collector. Only the files are written.
        "OTEL_LOGS_EXPORTER": "none",
        "OTEL_METRICS_EXPORTER": "none",
        "OTEL_TRACES_EXPORTER": "none",
        "OTEL_LOG_RAW_API_BODIES": f"file:{folder / 'requests'}",
    }


def _read(folder: Path, prefix: str, output: dict[str, Any]) -> Answer:
    """Put what happened in order: a request, the reply, the tools that ran, the next request."""
    everything = read_calls(folder)
    calls: dict[str, list[Call]] = defaultdict(list)
    for call in everything:
        if not isinstance(call_id := call.meta.get("claudecode/toolUseId"), str):
            raise SetupError("Claude Code did not say which call a tool run belongs to", _UPDATE)
        calls[call_id].append(call)
    denials = output.get("permission_denials") or ()
    denied = {denial["tool_use_id"]: denial["tool_name"] for denial in denials}
    events: list[Event] = []
    try:
        index = read_lines(folder / "requests" / "index.jsonl")
        if not index:
            raise ValueError
        for entry in index:
            request = _body(folder, entry["request_file"])
            events.append(Event("request", TRACE, payload=json.dumps(request)))
            if not (name := entry.get("response_file")):
                continue  # this attempt failed
            for block in _body(folder, name).get("content") or ():
                if block.get("type") != "tool_use":
                    continue
                if block["id"] in calls:
                    # Several runs for one ID are an error that the check reports.
                    events += [result(block["id"], call) for call in calls.pop(block["id"])]
                elif block["id"] in denied:
                    tool = block["name"].removeprefix(prefix)
                    events.append(Event("call_failed", TRACE, block["id"], tool))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise SetupError("Claude Code did not write its model requests", _UPDATE) from None
    for call_id, late in calls.items():  # no reply asked for them, so the check will be incomplete
        events += [result(call_id, call) for call in late]
    return Answer(
        str(output.get("result") or ""),
        tuple(events),
        tuple(dict.fromkeys(name.removeprefix(prefix) for name in denied.values())),
        with_two_versions(everything),
    )


def _prefix(server: Server) -> str:
    return f"mcp__{plain(server.name)}__"


def _body(folder: Path, name: str) -> Any:
    return json.loads((folder / "requests" / Path(name).name).read_text(encoding="utf-8"))


AGENT = Agent(
    title="Claude Code",
    name="Claude",
    program="claude",
    find_server=find_server,
    ask=ask,
    model="haiku",
    where=".mcp.json in this folder, or one that you added with claude mcp add",
    too_large="If the result is large, Claude Code gave the model only a preview of it. Return "
    "fewer rows or fields for each call, or raise MAX_MCP_OUTPUT_TOKENS.",
)
