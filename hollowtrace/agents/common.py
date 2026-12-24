"""What the commands for coding agents share: run the agent once, and read what it did."""

from __future__ import annotations

import contextlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from itertools import pairwise
from pathlib import Path
from typing import Any

from hollowtrace.agents import proxy
from hollowtrace.agents.servers import Server, SetupError
from hollowtrace.contextloss import ContextPolicy, check_events
from hollowtrace.contextloss.trace import Event, Kind
from hollowtrace.report import Finding, Note, Report

TRACE = "default"
_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@#\[\]-]*")
_TOOL = re.compile(r"[A-Za-z0-9_.-]+")
# The usual advice is for people who record by hand.
_FIXES = {
    "nothing-compared": "Ask something that {name} can only answer with one of the allowed tools.",
    "capture-unavailable": "Ask for a tool that returns text or JSON, and look for errors that "
    "the MCP server prints.",
    "uncaptured-result": "{name} answered this call without the MCP server. --debug prints "
    "what the server wrote.",
}
_CUT = ("replaced-by-text", "cut-off-text", "broken-json")


@dataclass(frozen=True, slots=True)
class Answer:
    text: str = field(repr=False)
    events: tuple[Event, ...] = field(repr=False)
    # Tools that the model wanted to use, but was not allowed to.
    denied: tuple[str, ...] = ()
    # Tools whose text says something else than their structured data.
    two_versions: tuple[str, ...] = ()
    notes: tuple[Note, ...] = ()


@dataclass(frozen=True, slots=True)
class Agent:
    """A coding agent that has a command of its own."""

    title: str  # Claude Code
    name: str  # who answers and uses the tools: Claude
    program: str
    find_server: Callable[[str], Server]
    ask: Callable[..., Answer]
    too_large: str  # the advice for a result that was cut
    where: str  # where --mcp looks
    model: str | None = None
    # Which half of a result reaches the model, if a server sends structured data and a text.
    half: str | None = "structured data"
    # It keeps the start and the end. What arrived after the cut cannot be counted then.
    cuts_middle: bool = False
    note: Note | None = None


def find_program(agent: Agent) -> str:
    if program := shutil.which(agent.program):
        return program
    raise SetupError(
        f"{agent.title} is not installed, or not on the PATH",
        f"Install it, run {agent.program} once and sign in.",
    )


def check_names(model: str | None, tools: Sequence[str] = ()) -> None:
    """Both go into a command line or into the settings of an agent."""
    if model is not None and not _MODEL.fullmatch(model):
        raise SetupError("This is not the name of a model", "Use for example --model sonnet.")
    if not all(map(_TOOL.fullmatch, tools)):
        raise SetupError(
            "The name of a tool has unusual characters",
            "Use letters, digits, _, - and . in the names of tools.",
        )


def check_answer(answer: Answer, policy: ContextPolicy, target: str, agent: Agent) -> Report:
    report = check_events(answer.events, policy, target=target)
    errors = tuple(
        replace(error, fix=_FIXES.get(error.code, error.fix).replace("{name}", agent.name))
        for error in report.errors
    )
    cuts = [finding for finding in report.findings if _is_cut(finding, agent)]
    cut = {finding.where["call_id"] for finding in cuts} if agent.cuts_middle else set()
    findings = tuple(
        replace(finding, fix=agent.too_large) if finding in cuts else finding
        for finding in report.findings
        if finding in cuts or finding.where["call_id"] not in cut
    )
    notes = (*report.notes, *([agent.note] if agent.note else []), *answer.notes)
    return replace(report, findings=findings, errors=errors, notes=notes)


def _is_cut(finding: Finding, agent: Agent) -> bool:
    if finding.code in _CUT:
        return True
    # A text without its middle is a text with another value.
    return agent.cuts_middle and (finding.code, finding.where["path"]) == ("changed-value", "$")


@contextmanager
def workspace() -> Iterator[Path]:
    """A folder for everything that a run writes. It is deleted after that."""
    folder = Path(tempfile.mkdtemp(prefix="hollowtrace-"))
    try:
        yield folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)
        if folder.exists():
            print(f"Delete {folder} yourself. It holds the conversation.", file=sys.stderr)


def through_proxy(folder: Path, server: Server, tools: Sequence[str] | None = None) -> list[str]:
    """The command that starts the server behind the proxy. Only ``tools`` get through."""
    spec = folder / "server.json"
    log = str(folder / "calls.jsonl")
    spec.write_text(json.dumps({**server.spec(), "log": log, "tools": tools}), "utf-8")
    return [sys.executable, "-I", str(Path(proxy.__file__)), str(spec)]


def run(
    command: list[str],
    title: str,
    *,
    given: str,
    timeout: float,
    show_errors: bool,
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
) -> tuple[int, str, str]:
    """Run an agent to its end. Return its exit code, output and errors."""
    process = subprocess.Popen(
        command,
        env=env,
        cwd=cwd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
    )
    try:
        # The question is not an argument, because it could be taken for an option.
        output, errors = process.communicate(given, timeout=timeout)
    except BaseException as error:
        proxy.kill(process, group=True)
        process.communicate()
        if isinstance(error, subprocess.TimeoutExpired):
            raise SetupError(
                f"{title} did not finish within {timeout:g} seconds",
                "Raise it with --timeout, or ask something simpler.",
            ) from None
        raise
    if show_errors and errors:
        print(errors, file=sys.stderr)
    return process.returncode, output, errors


def failed(agent: Agent, said: object) -> SetupError:
    """The agent ended with an error. What it said may quote data, so it goes to stderr only."""
    print(f"{agent.title}: {str(said or '').strip()}", file=sys.stderr)
    return SetupError(
        f"{agent.title} ended with an error",
        f"Its message is on stderr. Check that {agent.program} works by itself and is signed in.",
    )


def json_lines(text: str) -> list[dict[str, Any]]:
    """The JSON objects in the output of an agent. Other lines are skipped."""
    found = []
    for line in text.splitlines():
        with contextlib.suppress(ValueError, RecursionError):
            if isinstance(value := json.loads(line), dict):
                found.append(value)
    return found


def read_lines(file: Path) -> list[Any]:
    if not file.exists():
        return []
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]


@dataclass(slots=True)
class Call:
    """A call that reached the MCP server. ``started`` and ``ended`` are places in the log."""

    tool: str
    arguments: Any
    meta: dict[str, Any]
    started: int
    ended: int | None = None
    answer: Any = None


def read_calls(folder: Path) -> list[Call]:
    calls: dict[int, Call] = {}
    for place, entry in enumerate(read_lines(folder / "calls.jsonl")):
        if "answer" in entry:
            call = calls[entry["call"]]
            call.ended, call.answer = place, entry["answer"]
        else:
            meta = entry["meta"] if isinstance(entry["meta"], dict) else {}
            calls[entry["call"]] = Call(entry["tool"], entry["arguments"], meta, place)
    return [*calls.values()]


def pair(calls: Sequence[Call], seen: Sequence[tuple[str, str, Any]]) -> dict[str, Call]:
    """Find the call behind each ID, for agents that do not send the ID to the server.

    ``seen`` has the ID, the tool and the arguments of each call, in the order of the agent. Calls
    that nobody can tell apart are left out.
    """
    asked: dict[str, list[Call]] = defaultdict(list)
    known: dict[str, list[str]] = defaultdict(list)
    for call in calls:
        asked[_key(call.tool, call.arguments)].append(call)
    for call_id, tool, arguments in seen:
        known[_key(tool, arguments)].append(call_id)
    pairs: dict[str, Call] = {}
    for key, ids in known.items():
        group = asked[key]
        in_turn = all(
            one.ended is not None and one.ended < two.started for one, two in pairwise(group)
        )
        same = all(call.answer == group[0].answer for call in group)
        if len(ids) == len(group) and (in_turn or same):
            pairs |= zip(ids, group, strict=True)
    return pairs


def _key(tool: str, arguments: Any) -> str:
    return json.dumps([tool, arguments or {}], sort_keys=True)


def result(call_id: str, call: Call, *, text_first: bool = False) -> Event:
    """What the server answered, in the version that the agent passes on."""

    def event(kind: Kind, payload: Any = None, unavailable: str | None = None) -> Event:
        text = None if unavailable or kind == "call_failed" else json.dumps(payload)
        return Event(kind, TRACE, call_id, call.tool, payload=text, unavailable=unavailable)

    answer = call.answer
    if call.ended is None:
        return event("tool_result", unavailable="the MCP server did not answer")
    if not isinstance(answer, dict) or answer.get("isError"):
        return event("call_failed")
    structured = answer.get("structuredContent")
    if structured is not None and not (text_first and answer.get("content")):
        return event("tool_result", structured)
    if (texts := texts_of(answer)) is None:
        return event("tool_result", unavailable="it holds an image, a file or a link")
    if not any(texts):
        return event("tool_result", unavailable="the tool returned nothing")
    return event("tool_result", "\n".join(texts) if text_first else value_of(texts))


def lost_track(call_id: str, call: Call, why: str) -> Event:
    """A result that cannot be compared. The check is incomplete then."""
    return Event("tool_result", TRACE, call_id, call.tool, unavailable=why)


def without_id(calls: Sequence[Call], pairs: Mapping[str, Call], why: str) -> list[Event]:
    """The calls that :func:`pair` left out."""
    found = {id(call) for call in pairs.values()}
    rest = [call for call in calls if id(call) not in found]
    return [lost_track(f"unknown-{n}", call, why) for n, call in enumerate(rest, start=1)]


def texts_of(answer: Mapping[str, Any]) -> list[str] | None:
    """The text of a result, or None if it has anything else."""
    blocks = answer.get("content") or []
    if any(not isinstance(block, dict) or block.get("type") != "text" for block in blocks):
        return None
    return [str(block.get("text", "")) for block in blocks]


def value_of(texts: list[str]) -> Any:
    """Some servers send a list as one JSON text for each item. Other texts belong together."""
    if len(texts) > 1:
        try:
            return [json.loads(text) for text in texts]
        except (ValueError, RecursionError):
            pass
    return "\n".join(texts)


def with_two_versions(calls: Sequence[Call]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(call.tool for call in calls if _has_two_versions(call.answer)))


def _has_two_versions(answer: Any) -> bool:
    """Whether the content says something else than the structured data beside it.

    An agent may give the model only one of them. The content should be the same as text.
    """
    if not isinstance(answer, dict) or (data := answer.get("structuredContent")) is None:
        return False
    if not answer.get("content"):
        return False
    texts = texts_of(answer)
    if texts is None:
        return True
    same = [data]
    if isinstance(data, dict) and len(data) == 1:  # SDKs wrap what is not an object
        same += data.values()
    found: list[Any] = [value_of(texts), "\n".join(texts)]
    with contextlib.suppress(ValueError, RecursionError):
        found += [json.loads(texts[0]), [json.loads(text) for text in texts]]
    return not any(value in same for value in found)


def plain(name: str) -> str:
    """Names of servers and tools as agents write them."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", name)
