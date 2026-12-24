"""``hollowtrace claude``: ask Claude Code a question, and check what its model received.

It runs the ``claude`` command that is installed here, with the login it has. A proxy notes what
the MCP server returned, Claude Code writes down its model requests, and ContextLoss compares them.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from hollowtrace.claude_code import proxy
from hollowtrace.claude_code.servers import Server, SetupError, Tool, find_server, list_tools
from hollowtrace.contextloss import ContextPolicy, check_events
from hollowtrace.contextloss.trace import Event, Kind
from hollowtrace.report import Report

__all__ = [
    "Answer",
    "Server",
    "SetupError",
    "allowed_tools",
    "ask",
    "check_answer",
    "find_claude",
    "find_server",
    "list_tools",
]

_UPDATE = "Update Claude Code. This was tested with version 2.1.358."
_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@\[\]-]*")
# Set by a running Claude Code for its own children. A new one should not take itself for a child.
_SESSION = ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT", "CLAUDE_CODE_SESSION_ID")
_TRACE = "default"
# The usual advice is for people who record by hand.
_FIXES = {
    "nothing-compared": "Ask something that Claude can only answer with one of the allowed tools.",
    "capture-unavailable": "Ask for a tool that returns text or JSON, and look for errors that "
    "the MCP server prints.",
    "uncaptured-result": "Claude Code answered this call without the MCP server. --debug prints "
    "what the server wrote.",
}
_TOO_LARGE = (
    "If the result is large, Claude Code gave the model only a preview of it. Return fewer rows or "
    "fields for each call, or raise MAX_MCP_OUTPUT_TOKENS."
)


@dataclass(frozen=True, slots=True)
class Answer:
    text: str = field(repr=False)
    events: tuple[Event, ...] = field(repr=False)
    # Tools that Claude wanted to use, but was not allowed to.
    denied: tuple[str, ...] = ()
    # Tools whose text says something else than their structured data.
    two_versions: tuple[str, ...] = ()


def allowed_tools(tools: Sequence[Tool], chosen: Sequence[str]) -> list[str]:
    """The tools that Claude may use: the ones that were named, or those that only read."""
    names = [tool.name for tool in tools]
    has = f"It has: {', '.join(names) or 'none'}."
    if unknown := [name for name in chosen if name not in names]:
        raise SetupError(f"The MCP server has no tool called {', '.join(unknown)}", has)
    if allowed := [*chosen] or [tool.name for tool in tools if tool.read_only]:
        return allowed
    raise SetupError(
        "The MCP server marks no tool as read-only, so Claude may use none of them",
        f"Name each tool that Claude may really run, with --tool NAME. {has}",
    )


def check_answer(answer: Answer, policy: ContextPolicy, target: str) -> Report:
    report = check_events(answer.events, policy, target=target)
    errors = [replace(error, fix=_FIXES.get(error.code, error.fix)) for error in report.errors]
    findings = [
        replace(finding, fix=_TOO_LARGE)
        if finding.code in ("replaced-by-text", "cut-off-text", "broken-json")
        else finding
        for finding in report.findings
    ]
    return replace(report, findings=tuple(findings), errors=tuple(errors))


def find_claude() -> str:
    if claude := shutil.which("claude"):
        return claude
    raise SetupError(
        "Claude Code is not installed, or not on the PATH",
        "Install it, run claude once and sign in.",
    )


def ask(
    question: str,
    server: Server,
    tools: Sequence[str],
    *,
    model: str = "haiku",
    timeout: float = 300,
    show_errors: bool = False,
) -> Answer:
    """Run Claude Code once and read what it did. The files that it wrote are deleted after that."""
    if not _MODEL.fullmatch(model):
        raise SetupError("This is not the name of a model", "Use for example --model sonnet.")
    claude = find_claude()
    folder = Path(tempfile.mkdtemp(prefix="hollowtrace-"))
    try:
        command = _command(claude, folder, server, tools, model)
        output = _run(command, question, folder, timeout, show_errors)
        return _read(folder, _prefix(server), output)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
        if folder.exists():
            print(f"Delete {folder} yourself. It holds the conversation.", file=sys.stderr)


def _command(
    claude: str, folder: Path, server: Server, tools: Sequence[str], model: str
) -> list[str]:
    spec = folder / "server.json"
    spec.write_text(json.dumps({**server.spec(), "log": str(folder / "calls.jsonl")}), "utf-8")
    through = {"command": sys.executable, "args": ["-I", str(Path(proxy.__file__)), str(spec)]}
    config = folder / "mcp.json"
    config.write_text(json.dumps({"mcpServers": {_plain(server.name): through}}), "utf-8")
    allowed = ",".join(_prefix(server) + _plain(tool) for tool in tools)
    return [
        *(claude, "-p", "--output-format", "json", "--model", model, "--no-session-persistence"),
        *("--mcp-config", str(config), "--strict-mcp-config", "--allowedTools", allowed),
        # None of its own tools and none of the user's settings, so that nothing else can happen.
        *("--tools", "", "--setting-sources", ""),
    ]


def _run(
    command: list[str], question: str, folder: Path, timeout: float, show_errors: bool
) -> dict[str, Any]:
    environment = {name: value for name, value in os.environ.items() if name not in _SESSION}
    environment |= {
        "CLAUDE_CODE_ENABLE_TELEMETRY": "1",
        # Nothing is sent to a collector. Only the files are written.
        "OTEL_LOGS_EXPORTER": "none",
        "OTEL_METRICS_EXPORTER": "none",
        "OTEL_TRACES_EXPORTER": "none",
        "OTEL_LOG_RAW_API_BODIES": f"file:{folder / 'requests'}",
    }
    # In the user's folder, because Claude Code tells the server which folder it runs in.
    process = subprocess.Popen(
        command,
        env=environment,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
    )
    try:
        # The question is not an argument, because it could be taken for an option.
        output, errors = process.communicate(question, timeout=timeout)
    except BaseException as error:
        proxy.kill(process, group=True)
        process.communicate()
        if isinstance(error, subprocess.TimeoutExpired):
            raise SetupError(
                f"Claude Code did not finish within {timeout:g} seconds",
                "Raise it with --timeout, or ask something simpler.",
            ) from None
        raise
    if show_errors and errors:
        print(errors, file=sys.stderr)
    try:
        answer = json.loads(output)
    except (ValueError, RecursionError):
        answer = None
    if not isinstance(answer, dict) or answer.get("is_error") or process.returncode != 0:
        said = answer.get("result") if isinstance(answer, dict) else output or errors
        print(f"Claude Code: {str(said or '').strip()}", file=sys.stderr)
        raise SetupError(
            "Claude Code ended with an error",
            "Its message is on stderr. Check that claude works by itself and is signed in.",
        )
    return answer


def _read(folder: Path, prefix: str, output: dict[str, Any]) -> Answer:
    """Put what happened in order: a request, the reply, the tools that ran, the next request."""
    log = folder / "calls.jsonl"
    calls: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in _lines(log) if log.exists() else ():
        if entry["call_id"] is None:
            raise SetupError("Claude Code did not say which call a tool run belongs to", _UPDATE)
        calls[entry["call_id"]].append(entry)
    denials = output.get("permission_denials") or ()
    denied = {denial["tool_use_id"]: denial["tool_name"] for denial in denials}
    events: list[Event] = []
    try:
        for entry in _lines(folder / "requests" / "index.jsonl"):
            request = _body(folder, entry["request_file"])
            events.append(Event("request", _TRACE, payload=json.dumps(request)))
            if not (name := entry.get("response_file")):
                continue  # this attempt failed
            for block in _body(folder, name).get("content") or ():
                if block.get("type") != "tool_use":
                    continue
                if block["id"] in calls:
                    events += _results(calls.pop(block["id"]))
                elif block["id"] in denied:
                    tool = block["name"].removeprefix(prefix)
                    events.append(Event("call_failed", _TRACE, block["id"], tool))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise SetupError("Claude Code did not write its model requests", _UPDATE) from None
    for entries in calls.values():  # no reply asked for them, so the check will be incomplete
        events += _results(entries)
    return Answer(
        str(output.get("result") or ""),
        tuple(events),
        tuple(dict.fromkeys(name.removeprefix(prefix) for name in denied.values())),
        tuple(
            dict.fromkeys(
                entry["tool"]
                for entry in (_lines(log) if log.exists() else ())
                if _has_two_versions(entry.get("answer"))
            )
        ),
    )


def _results(entries: Sequence[dict[str, Any]]) -> list[Event]:
    """What the server answered to one call. Several answers are an error that the check reports."""
    call_id, tool = entries[0]["call_id"], entries[0]["tool"]

    def event(kind: Kind, payload: Any = None, unavailable: str | None = None) -> Event:
        text = None if unavailable or kind == "call_failed" else json.dumps(payload)
        return Event(kind, _TRACE, call_id, tool, payload=text, unavailable=unavailable)

    answers = [entry["answer"] for entry in entries if "answer" in entry]
    if not answers:
        return [event("tool_result", unavailable="the MCP server did not answer")]
    events = []
    for answer in answers:
        if not isinstance(answer, dict) or answer.get("isError"):
            events.append(event("call_failed"))
        elif answer.get("structuredContent") is not None:
            events.append(event("tool_result", answer["structuredContent"]))
        elif (texts := _texts(answer)) is None:
            reason = "it holds an image, a file or a link"
            events.append(event("tool_result", unavailable=reason))
        elif not any(texts):
            events.append(event("tool_result", unavailable="the tool returned nothing"))
        else:
            events.append(event("tool_result", _value(texts)))
    return events


def _texts(answer: dict[str, Any]) -> list[str] | None:
    """The text of a result, or None if it has anything else."""
    blocks = answer.get("content") or []
    if any(not isinstance(block, dict) or block.get("type") != "text" for block in blocks):
        return None
    return [str(block.get("text", "")) for block in blocks]


def _value(texts: list[str]) -> Any:
    """Some servers send a list as one JSON text for each item. Other texts belong together."""
    if len(texts) > 1:
        try:
            return [json.loads(text) for text in texts]
        except (ValueError, RecursionError):
            pass
    return "\n".join(texts)


def _has_two_versions(answer: Any) -> bool:
    """Whether the content says something else than the structured data beside it.

    Claude Code gives the model only the structured data. The content should be the same as text.
    """
    if not isinstance(answer, dict) or (data := answer.get("structuredContent")) is None:
        return False
    if not answer.get("content"):
        return False
    texts = _texts(answer)
    if texts is None:
        return True
    same = [data]
    if isinstance(data, dict) and len(data) == 1:  # SDKs wrap what is not an object
        same += data.values()
    found: list[Any] = [_value(texts), "\n".join(texts)]
    with contextlib.suppress(ValueError, RecursionError):
        found += [json.loads(texts[0]), [json.loads(text) for text in texts]]
    return not any(value in same for value in found)


def _prefix(server: Server) -> str:
    return f"mcp__{_plain(server.name)}__"


def _plain(name: str) -> str:
    """Names of servers and tools as Claude Code writes them."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", name)


def _lines(file: Path) -> list[Any]:
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]


def _body(folder: Path, name: str) -> Any:
    return json.loads((folder / "requests" / Path(name).name).read_text(encoding="utf-8"))
