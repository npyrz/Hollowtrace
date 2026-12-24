"""What was observed, in order: tool results, stages in between, and outgoing requests.

Values are kept as JSON text from the moment they are recorded, so nothing that happens to
the original object later can change the evidence.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, get_args

TRACE_VERSION = 1

Kind = Literal["tool_result", "stage", "request", "call_failed", "tool_run", "reply"]
_KINDS: tuple[Kind, ...] = get_args(Kind)
# A run has no call ID, because the function that ran did not know it.
_WITHOUT_CALL_ID = ("request", "tool_run", "reply")


class TraceError(ValueError):
    """A trace file that cannot be used. Messages give line numbers, never contents."""


@dataclass(frozen=True, slots=True)
class Event:
    """One observation. ``payload`` is JSON text, or None when capturing it failed."""

    kind: Kind
    trace_id: str
    call_id: str | None = None
    tool: str | None = None
    stage: str | None = None
    payload: str | None = field(default=None, repr=False)
    unavailable: str | None = None

    def value(self) -> Any:
        if self.payload is None:
            raise ValueError("this observation has no payload")
        return json.loads(self.payload)


def dump_events(events: Iterable[Event]) -> str:
    """Serialize events as JSON Lines with a header and an explicit end marker."""
    lines = [json.dumps({"hollowtrace_trace": TRACE_VERSION})]
    count = 0
    for event in events:
        record: dict[str, Any] = {"event": event.kind, "trace_id": event.trace_id}
        for name in ("call_id", "tool", "stage", "unavailable"):
            if getattr(event, name) is not None:
                record[name] = getattr(event, name)
        if event.payload is not None:
            record["value"] = event.value()
        lines.append(json.dumps(record, separators=(",", ":")))
        count += 1
    lines.append(json.dumps({"event": "end", "events": count}))
    return "\n".join(lines) + "\n"


def write_trace(events: Iterable[Event], path: Path) -> None:
    """Write a trace in one step, so an interrupted run never leaves half a file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(dump_events(events))
        Path(name).replace(path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def read_trace(path: Path) -> list[Event]:
    """Load a trace file, refusing anything damaged or cut off."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise TraceError("the file does not exist") from None
    except UnicodeDecodeError:
        raise TraceError("the file is not UTF-8 text") from None
    except OSError as error:
        raise TraceError(f"the file cannot be read ({type(error).__name__})") from None

    lines = [(n, line) for n, line in enumerate(text.split("\n"), start=1) if line.strip()]
    if not lines:
        raise TraceError("the file is empty")
    header = _parse_line(*lines[0])
    if "hollowtrace_trace" not in header:
        raise TraceError('line 1 is not a trace header like {"hollowtrace_trace": 1}')
    if header["hollowtrace_trace"] != TRACE_VERSION:
        raise TraceError(f"this version reads trace format {TRACE_VERSION} only")

    events: list[Event] = []
    end: dict[str, Any] | None = None
    for number, line in lines[1:]:
        if end is not None:
            raise TraceError(f"line {number} comes after the end marker")
        record = _parse_line(number, line)
        if record.get("event") == "end":
            end = record
        else:
            events.append(_event(number, record))
    if end is None:
        raise TraceError("the end marker is missing, so the trace was cut off while being written")
    if end.get("events") != len(events):
        raise TraceError("the end marker does not match the number of events")
    return events


def _parse_line(number: int, line: str) -> dict[str, Any]:
    try:
        record = json.loads(line)
    except (ValueError, RecursionError):
        # The decoder's own message is dropped on purpose: its exception carries the input.
        raise TraceError(f"line {number} is not valid JSON") from None
    if not isinstance(record, dict):
        raise TraceError(f"line {number} is not a JSON object")
    return record


def _event(number: int, record: dict[str, Any]) -> Event:
    kind = record.get("event")
    if kind not in _KINDS:
        raise TraceError(f"line {number} has no known event type")
    trace_id = record.get("trace_id", "default")
    texts = {name: record.get(name) for name in ("call_id", "tool", "stage", "unavailable")}
    if not isinstance(trace_id, str) or any(
        value is not None and not isinstance(value, str) for value in texts.values()
    ):
        raise TraceError(f"line {number} has an identifier that is not a string")
    if kind not in _WITHOUT_CALL_ID and not texts["call_id"]:
        raise TraceError(f"line {number} needs a call_id")
    if kind == "stage" and not texts["stage"]:
        raise TraceError(f"line {number} needs a stage name")
    try:
        payload = json.dumps(record["value"]) if "value" in record else None
    except RecursionError:
        raise TraceError(f"line {number} is nested too deeply") from None
    if kind != "call_failed" and payload is None and not texts["unavailable"]:
        raise TraceError(f"line {number} has neither a value nor a reason it is unavailable")
    return Event(kind, trace_id, payload=payload, **texts)
