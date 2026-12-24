"""``hollowtrace antigravity``: ask Antigravity a question, and check what it kept of each result.

Antigravity does not show its model requests. A hook writes down the text that it has for each tool
call, which is one step before that.
"""

from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hollowtrace.agents import antigravity_hook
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
    plain,
    read_calls,
    read_lines,
    result,
    run,
    through_proxy,
    with_two_versions,
    workspace,
)
from hollowtrace.agents.servers import Server, SetupError, pick, read_json, read_server, table
from hollowtrace.contextloss.trace import Event
from hollowtrace.report import Note

_UPDATE = "Update Antigravity. This was tested with version 1.6.4."
_ID = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}")


def find_server(name: str) -> Server:
    """Look for a server where Antigravity keeps them: in this folder, then for this user."""
    places = [
        (table(read_json(folder / "mcp_config.json"), "mcpServers"), "mcp_config.json")
        for folder in (Path.cwd() / ".agents", Path.home() / ".gemini" / "config")
    ]
    entry, file = pick("Antigravity", name, places)
    return read_server("Antigravity", name, entry, file)


def ask(
    question: str,
    server: Server,
    tools: Sequence[str],
    *,
    model: str | None = None,
    timeout: float = 300,
    show_errors: bool = False,
) -> Answer:
    """Run Antigravity once and read what it did. The conversation is deleted after that."""
    check_names(model, tools)
    agy = find_program(AGENT)
    with workspace() as folder:
        work = _prepare(folder, server, tools)
        command = [agy, "--no-server", "--input-format", "stream-json"]
        command += ["--output-format", "stream-json", "--disable-slash-commands"]
        command += ["--settings", str(folder / "settings.json")]
        command += ["--log-file", str(folder / "agy.log"), *(["--model", model] if model else [])]
        message = {"event": "user", "message": {"role": "user", "content": question}}
        try:
            code, output, errors = run(
                [*command, "--print="],
                AGENT.title,
                given=json.dumps(message) + "\n",
                timeout=timeout,
                show_errors=show_errors,
                cwd=work,
            )
        finally:
            _forget(agy, folder, work)
        ends = [
            event.get("result") for event in json_lines(output) if event.get("event") == "result"
        ]
        end = ends[-1] if ends and isinstance(ends[-1], dict) else {}
        if code != 0 or end.get("status") != "SUCCESS":
            raise failed(AGENT, end.get("error") or errors or output)
        return _read(folder, plain(server.name), str(end.get("response") or ""))


def _prepare(folder: Path, server: Server, tools: Sequence[str]) -> Path:
    """A project of its own, so that nothing is written into the project of the user."""
    work = folder / "work"
    settings = work / ".agents"
    settings.mkdir(parents=True)
    name = plain(server.name)
    command, *args = through_proxy(folder, server, tools)
    shop = {"command": command, "args": args, "enabledTools": [*tools]}
    _write(settings / "mcp_config.json", {"mcpServers": {name: shop}})
    log = str(folder / "hook.jsonl")
    _write(folder / "hook.json", {"log": log, "server": name, "tools": [*tools]})
    hook = [sys.executable, "-I", str(Path(antigravity_hook.__file__)), str(folder / "hook.json")]
    line = subprocess.list2cmdline(hook) if sys.platform == "win32" else shlex.join(hook)
    handler = {"type": "command", "command": line}
    tool_events = [{"matcher": ".*", "hooks": [handler]}]
    hooks = {"PreToolUse": tool_events, "PostToolUse": tool_events, "PreInvocation": [handler]}
    _write(settings / "hooks.json", {"hollowtrace": hooks})
    # The hook denies the same. These rules also hold if it cannot run.
    outside = ("command", "write_file", "read_url", "execute_url", "download_url")
    rules = {
        "allow": [f"mcp({name}/{tool})" for tool in tools],
        "deny": [f"{action}(*)" for action in outside],
    }
    _write(folder / "settings.json", {"permissions": rules})
    return work


def _write(file: Path, value: Any) -> None:
    file.write_text(json.dumps(value), encoding="utf-8")


def _forget(agy: str, folder: Path, work: Path) -> None:
    """Delete the conversation of this run. Antigravity has no option to save none."""
    file = folder / "hook.jsonl"
    try:
        log = json_lines(file.read_text(encoding="utf-8"))
    except OSError:
        return  # it did not get that far
    for conversation in {str(entry.get("conversation")) for entry in log}:
        if _ID.fullmatch(conversation):
            command = [agy, "conversations", "clean", "--yes", conversation]
            try:
                run(command, AGENT.title, given="", timeout=30, show_errors=False, cwd=work)
            except (OSError, SetupError):
                continue
            # The command leaves the transcript and the large results here.
            kept = Path.home() / ".gemini" / "antigravity-cli" / "brain" / conversation
            shutil.rmtree(kept, ignore_errors=True)


def _read(folder: Path, name: str, text: str) -> Answer:
    calls = read_calls(folder)
    try:
        log = read_lines(folder / "hook.jsonl")
        log = [entry for entry in log if entry.get("server") == name]
        kept = {str(entry["step"]): entry for entry in log if "result" in entry}
        denied = [entry["tool"] for entry in log if entry.get("allowed") is False and entry["tool"]]
        events = [_result(call, kept) for call in calls]
        outputs = [
            {"call_id": event.call_id, "content": kept[_step(call)]["result"]}
            for call, event in zip(calls, events, strict=True)
            if event.unavailable is None and event.kind == "tool_result"
        ]
    except (ValueError, KeyError, TypeError, AttributeError):
        raise SetupError("Antigravity gave a hook something that cannot be read", _UPDATE) from None
    events.append(Event("request", TRACE, payload=json.dumps({"tool_outputs": outputs})))
    return Answer(
        text,
        tuple(events),
        denied=tuple(dict.fromkeys(denied)),
        two_versions=with_two_versions(calls),
    )


def _step(call: Call) -> str:
    """The step of the conversation that made this call. The token ends with its number."""
    return str(call.meta.get("progressToken")).rpartition(":")[2]


def _result(call: Call, kept: dict[str, dict[str, Any]]) -> Event:
    call_id = f"step-{_step(call)}"
    entry = kept.get(_step(call))
    if entry is None or entry["tool"] != call.tool:
        return lost_track(call_id, call, "Antigravity did not show what it received")
    event = result(call_id, call, text_first=True)
    if event.kind == "tool_result" and (entry["error"] or not isinstance(entry["result"], str)):
        return lost_track(call_id, call, "Antigravity reported an error for this call")
    return event


AGENT = Agent(
    title="Antigravity",
    name="the model",
    program="agy",
    find_server=find_server,
    ask=ask,
    where="mcp_config.json in .agents in this folder, or in ~/.gemini/config",
    half="text",
    too_large="If the result is large, Antigravity saved it to a file and gave the model only the "
    "path. Return fewer rows or fields for each call.",
    note=Note(
        "request-not-visible",
        "Antigravity does not show its model requests. This compares what it received from the "
        "tool, one step before that. The report calls it a request",
    ),
)
