"""``hollowtrace codex``: ask Codex a question, and check what reached the model.

In Codex, the model writes a script that calls the tool, and reads what the script prints. So there
are two steps. The script must receive the whole result, and Codex must not cut what it prints.
If the script itself prints less, or sets a low limit, that is a choice of the model and no loss.
"""

from __future__ import annotations

import json
import os
import re
import tomllib
from collections.abc import Iterator, Sequence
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
    result,
    run,
    texts_of,
    through_proxy,
    value_of,
    with_two_versions,
    workspace,
)
from hollowtrace.agents.servers import Server, SetupError, pick, read_server, table
from hollowtrace.contextloss.trace import Event
from hollowtrace.report import Note

_UPDATE = "Update Codex. This was tested with version 0.180.0."
# What else the model could use. A flag that this version does not know would be an error.
_OFF = (
    *("apps", "plugins", "hooks", "shell_tool", "unified_exec", "multi_agent", "goals"),
    *("browser_use", "browser_use_external", "in_app_browser", "computer_use", "tool_suggest"),
    *("image_generation", "view_image"),
)
# Codex cuts in two places. Only the first one writes the warning.
_CUT = re.compile(
    r"(?P<warning>Warning: truncated output \(original token count: \d+\)\n"
    r"(?:Total output lines: \d+\n)?\n?)?"
    r"(?P<kept>.*?)(?P<mark>…\d+ (?:tokens|chars) truncated…)",
    re.S,
)
_OMITTED = re.compile(r"\s*\[omitted \d+ text items")
# The model can write a limit for the output into the first line of its script.
_LIMIT = re.compile(r"\s*//\s*@exec:.*?[\"']?max_output_tokens[\"']?\s*:\s*(\d+)")


def find_server(name: str) -> Server:
    """Look for a server where Codex keeps them: in this folder, then for this user."""
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    places = [
        (table(_read_toml(folder / "config.toml"), "mcp_servers"), "config.toml")
        for folder in (Path.cwd() / ".codex", home)
    ]
    entry, file = pick("Codex", name, places)
    return read_server("Codex", name, entry, file)


def _read_toml(file: Path) -> Any:
    try:
        return tomllib.loads(file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RecursionError):
        raise SetupError(
            f"{file.name} cannot be read", "Repair the file, or give the command after --."
        ) from None


def ask(
    question: str,
    server: Server,
    tools: Sequence[str],
    *,
    model: str | None = None,
    timeout: float = 300,
    show_errors: bool = False,
) -> Answer:
    """Run Codex once and read what it did. Codex saves no session."""
    check_names(model, tools)
    codex = find_program(AGENT)
    with workspace() as folder:
        work = folder / "work"
        work.mkdir()
        _, listed, _ = run(
            [codex, "features", "list"],
            AGENT.title,
            given="",
            timeout=60,
            show_errors=show_errors,
            cwd=work,
        )
        known = {line.split()[0] for line in listed.splitlines() if line.strip()}
        code, output, errors = run(
            _command(codex, folder, server, tools, model, [name for name in _OFF if name in known]),
            AGENT.title,
            given=question,
            timeout=timeout,
            show_errors=show_errors,
            env={**os.environ, "CODEX_ROLLOUT_TRACE_ROOT": str(folder / "trace")},
            cwd=work,
        )
        events = json_lines(output)
        problems = [
            event.get("message") or event.get("error")
            for event in events
            if event.get("type") in ("error", "turn.failed")
        ]
        if code != 0:
            raise failed(AGENT, problems[-1] if problems else errors or output)
        return _read(folder, _state(codex, folder, work), events, plain(server.name))


def _command(
    codex: str,
    folder: Path,
    server: Server,
    tools: Sequence[str],
    model: str | None,
    off: Sequence[str],
) -> list[str]:
    command, *args = through_proxy(folder, server, tools)
    place = f"mcp_servers.{plain(server.name)}"
    settings = {
        "approval_policy": _toml("never"),
        "web_search": _toml("disabled"),
        f"{place}.command": _toml(command),
        f"{place}.args": f"[{','.join(map(_toml, args))}]",
        f"{place}.enabled_tools": f"[{','.join(map(_toml, tools))}]",
        f"{place}.default_tools_approval_mode": _toml("approve"),
    }
    return [
        *(codex, "exec", "--json", "--ephemeral", "--ignore-user-config", "--ignore-rules"),
        *("--skip-git-repo-check", "--sandbox", "read-only"),
        *(part for name in off for part in ("--disable", name)),
        *(part for name, value in settings.items() for part in ("-c", f"{name}={value}")),
        *(["--model", model] if model else []),
        "-",
    ]


def _toml(text: str) -> str:
    """A TOML text without double quotes, which a command file on Windows would change."""
    if "'" in text:
        raise SetupError("The path of Python or of the temporary folder has a '", "Use another.")
    return f"'{text}'"


def _state(codex: str, folder: Path, work: Path) -> dict[str, Any]:
    """Codex records its run in its own format. It has a command that turns this into JSON."""
    unreadable = SetupError("Codex did not write down what its model read", _UPDATE)
    traces = [*(folder / "trace").glob("trace-*")]
    if len(traces) != 1:
        raise unreadable
    file = folder / "state.json"
    command = [codex, "debug", "trace-reduce", "-o", str(file), str(traces[0])]
    run(command, AGENT.title, given="", timeout=60, show_errors=False, cwd=work)
    try:
        state = json.loads(file.read_text(encoding="utf-8"))
        if state["recording_status"] != "complete":
            raise unreadable
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        raise unreadable from None
    return state if isinstance(state, dict) else {}


def _read(
    folder: Path, state: dict[str, Any], output: Sequence[dict[str, Any]], name: str
) -> Answer:
    items = [event["item"] for event in output if event.get("type") == "item.completed"]
    said = [item["text"] for item in items if item.get("type") == "agent_message"]
    calls = read_calls(folder)
    events: list[Event] = []
    outputs = []
    picked = []
    try:
        made = [
            item
            for item in items
            if item.get("type") == "mcp_tool_call" and item.get("server") == name
        ]
        pairs = pair(calls, [(item["id"], item["tool"], item["arguments"]) for item in made])
        received = {id(call): item for item in made if (call := pairs.get(item["id"]))}
        for call in calls:
            call_id = call.meta["callId"]
            item = received.get(id(call))
            event = result(call_id, call)
            if event.kind == "tool_result" and event.unavailable is None:
                sent = _sent(state, call_id, call, item)
                if isinstance(sent, _Unclear):
                    event = lost_track(call_id, call, sent.why)
                else:
                    outputs.append({"call_id": call_id, "content": sent.content})
                    if sent.picked:
                        picked.append(call.tool)
            events.append(event)
    except (ValueError, KeyError, TypeError, AttributeError):
        raise SetupError("Codex wrote down its run in an unknown format", _UPDATE) from None
    events.append(Event("request", TRACE, payload=json.dumps({"tool_outputs": outputs})))
    notes = [
        Note(
            "script-chose",
            "A script that the model wrote received the whole result, and gave the model something "
            "else, such as a count, or the model asked for less output. That was its choice, so it "
            "is not a loss",
            {"tool": tool},
        )
        for tool in dict.fromkeys(picked)
    ]
    return Answer(
        str(said[-1]) if said else "",
        tuple(events),
        two_versions=with_two_versions(calls),
        notes=tuple(notes),
    )


class _Sent:
    """What to compare with the result. ``picked`` says that the model read something else."""

    def __init__(self, value: Any, *, picked: bool = False) -> None:
        self.content = value if isinstance(value, str) else json.dumps(value)
        self.picked = picked


class _Unclear:
    def __init__(self, why: str) -> None:
        self.why = why


def _sent(
    state: dict[str, Any], call_id: str, call: Call, item: dict[str, Any] | None
) -> _Sent | _Unclear:
    made = state["tool_calls"][call_id]
    script = made["requester"]["type"] != "model"
    if script:
        cell = state["code_cells"][made["requester"]["code_cell_id"]]
        outputs = _outputs_since(state, cell["output_item_ids"])
    else:  # older models call the tool directly
        outputs = made["model_visible_output_item_ids"]
    texts = [*_read_by_model(state, outputs)]
    whole = result(call_id, call).value()
    if any(_is_whole(text, call.answer) for text, _ in texts):
        return _Sent(whole)
    # If the model asked for no more than this, the cut was its own choice.
    by_codex = [text for text, asked in texts if not asked]
    own = json.dumps(call.answer, ensure_ascii=False)
    cut = [
        match
        for text in by_codex
        if (match := _CUT.match(text)) and (match["warning"] or match["mark"] not in own)
    ]
    for match in cut:
        if _is_start(match["kept"], call.answer):
            # A script can print a result in many ways, and some would look like other damage. So
            # the result itself is cut at about the same place.
            text = whole if isinstance(whole, str) else json.dumps(whole)
            return _Sent(text[: min(len(match["kept"]), len(text) - 1)])
    if cut or any(_OMITTED.match(text) for text in by_codex):
        return _Unclear("Codex cut what the script of the model printed")
    if not script:
        return _Unclear("Codex gave the model something that cannot be compared")
    if item is None or not isinstance(got := item.get("result"), dict):
        return _Unclear("Codex did not show what the script received")
    answer = {"content": got.get("content"), "structuredContent": got.get("structured_content")}
    event = result(call_id, Call(call.tool, None, {}, 0, 0, answer))
    if event.unavailable or event.kind != "tool_result":
        return _Unclear("Codex did not show what the script received")
    return _Sent(event.value(), picked=event.value() == whole)


def _outputs_since(state: dict[str, Any], own: Sequence[str]) -> list[str]:
    """The outputs of this script and of later ones, which can print what this one stored."""
    items = state["conversation_items"]
    if not own:
        return []
    first = min(items[name]["accepted_seq"] for name in own)
    outputs = {
        name: item["accepted_seq"]
        for name, item in items.items()
        if item["kind"].endswith("_output") and item["accepted_seq"] >= first
    }
    return sorted(outputs, key=lambda name: outputs[name])


def _read_by_model(state: dict[str, Any], names: Sequence[str]) -> Iterator[tuple[str, bool]]:
    """Each text, and whether it is as long as the model itself allowed."""
    items = state["conversation_items"]
    requests = [set(call["request_item_ids"]) for call in state["inference_calls"].values()]
    for name in names:
        if any(name in request for request in requests):
            parts = items[name]["body"]["parts"]
            texts = [part["text"] for part in parts if part["type"] == "text"]
            limit = _limit(items, items[name].get("call_id"))
            # Codex counts four bytes as a token.
            size = sum(len(text.encode("utf-8", "replace")) for text in texts)
            for text in texts:
                yield text, limit is not None and size >= 4 * limit


def _limit(items: dict[str, Any], call_id: str | None) -> int | None:
    """How many tokens the model wanted to read of what its script prints."""
    for item in items.values():
        if call_id and item["kind"] == "custom_tool_call" and item.get("call_id") == call_id:
            for part in item["body"]["parts"]:
                if match := _LIMIT.match(part.get("source") or ""):
                    return int(match[1])
    return None


def _is_whole(text: str, answer: dict[str, Any]) -> bool:
    names = ("content", "structuredContent")
    printed = _decoded(text)
    if isinstance(printed, dict) and isinstance(printed.get("content"), list):
        # The script printed all that the tool returned.
        return all(printed.get(name) == answer.get(name) for name in names)
    known = [answer.get("structuredContent")]
    if not with_two_versions([Call("", None, {}, 0, 0, answer)]):
        texts = texts_of(answer) or []
        known += [answer.get("content"), value_of(texts), "\n".join(texts)]
        known += [_decoded(part) for part in ("\n".join(texts), *texts[:1])]
    return any(value is not None and value in (text, printed) for value in known)


def _is_start(kept: str, answer: dict[str, Any]) -> bool:
    """Whether this is how the whole result begins, in one of the ways that a script prints it."""
    start = "".join(kept.split())
    data = [answer, answer.get("structuredContent"), *(texts_of(answer) or [])]
    forms = [text if isinstance(text, str) else _printed(text) for text in data if text is not None]
    # The order of the first two is fixed, but other members can come after them.
    forms.append(_printed({name: answer.get(name) for name in ("content", "structuredContent")}))
    return any("".join(form.split()).startswith(start) for form in forms) and bool(start)


def _printed(value: Any) -> str:
    """As ``JSON.stringify`` writes it, except for spaces."""
    return json.dumps(value, ensure_ascii=False)


def _decoded(text: str) -> Any:
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        return None


AGENT = Agent(
    title="Codex",
    name="the model",
    program="codex",
    find_server=find_server,
    ask=ask,
    where="config.toml in .codex in this folder, or one that you added with codex mcp add",
    half=None,  # the script receives both
    cuts_middle=True,
    too_large="Codex cut what the model printed, because it was too large. Return fewer rows or "
    "fields for each call.",
)
