"""Work out what a serialized tool output really contains.

Outgoing requests carry tool results as strings. A string may be intact JSON, JSON that was
cut off, a Python ``repr`` or prose. Each needs a different answer, so each gets its own form.
"""

from __future__ import annotations

import ast
import json
import re
import warnings
from dataclasses import dataclass, field
from json.decoder import scanstring  # type: ignore[attr-defined]
from typing import Any, Literal

Form = Literal["json", "wrapped-json", "python-repr", "broken-json", "text"]

_MAX_REPR_CHARS = 5_000_000
_SPACE = re.compile(r"[ \t\n\r]*")
_NUMBER = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?")
_WORDS = {"true": True, "false": False, "null": None}
_JSON_START = re.compile(r'\{\s*(?:"|\}|\Z)|\[\s*(?:[\[{"\-\d\]]|true|false|null|\Z)')


@dataclass(frozen=True, slots=True)
class Decoded:
    """The structure found in a string. ``stopped_at`` is set when the JSON is broken."""

    form: Form
    value: Any = field(repr=False)
    length: int = 0
    stopped_at: int | None = None


def decode(text: str) -> Decoded:
    """Decode a string that is expected to hold a JSON object or array."""
    try:
        return Decoded("json", json.loads(text), len(text))
    except ValueError:  # also for a number with more digits than Python reads
        pass

    literal = _python_literal(text)
    if isinstance(literal, dict | list):
        return Decoded("python-repr", literal, len(text))

    start = _JSON_START.search(text)
    if not start:
        return Decoded("text", text, len(text))
    try:
        value, _ = json.JSONDecoder().raw_decode(text, start.start())
    except ValueError:
        value, stopped_at = recover(text, start.start())
        return Decoded("broken-json", value, len(text), stopped_at)
    return Decoded("wrapped-json", value, len(text))


def parse_container(text: str) -> Any | None:
    """Return the object or array encoded in ``text``, or None for anything else."""
    if text.lstrip()[:1] not in ("{", "["):
        return None
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict | list) else None


def _python_literal(text: str) -> Any | None:
    """Read a Python ``repr`` such as ``{'id': 1, 'ok': True}`` without evaluating code."""
    if len(text) > _MAX_REPR_CHARS or text.lstrip()[:1] not in ("{", "[", "("):
        return None
    try:
        with warnings.catch_warnings():
            # Compiler warnings quote the source line, which would leak raw values to stderr.
            warnings.simplefilter("ignore")
            literal = ast.literal_eval(text.strip())
        return json.loads(json.dumps(literal))
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return None


class _Stopped(Exception):
    """The scanner reached the point where the JSON stops making sense."""

    def __init__(self, at: int) -> None:
        self.at = at


def recover(text: str, start: int = 0) -> tuple[Any, int]:
    """Read as much broken JSON as possible.

    Returns the containers with only the members that arrived complete, plus the offset where
    reading stopped. A number or string touching the cut is dropped, because ``12`` may have
    been ``1234``. So is an array element that was cut in half.
    """
    root: list[Any] = []
    try:
        _value(text, start, root.append)
    except _Stopped as stop:
        return (root[0] if root else None), stop.at
    return root[0], len(text)


def _skip(text: str, at: int) -> int:
    found = _SPACE.match(text, at)
    return found.end() if found else at


def _value(text: str, at: int, emit: Any) -> int:
    """Read one value at ``at`` and hand it to ``emit``.

    Containers are emitted before their contents, so whatever was read survives a stop.
    """
    at = _skip(text, at)
    head = text[at : at + 1]
    if head == "{":
        members: dict[str, Any] = {}
        emit(members)
        return _object(text, at + 1, members)
    if head == "[":
        items: list[Any] = []
        emit(items)
        return _array(text, at + 1, items)
    if head == '"':
        value, end = _string(text, at)
        emit(value)
        return end
    for word, meaning in _WORDS.items():
        if text.startswith(word, at):
            emit(meaning)
            return at + len(word)
    number = _NUMBER.match(text, at)
    if not number or number.end() == len(text):
        raise _Stopped(len(text) if number else at)
    try:
        emit(json.loads(number.group()))
    except ValueError:  # more digits than Python reads
        raise _Stopped(at) from None
    return number.end()


def _string(text: str, at: int) -> tuple[str, int]:
    try:
        value, end = scanstring(text, at + 1, False)
    except ValueError:
        # Either unterminated or an escape cut in half. Both mean the value did not arrive.
        raise _Stopped(len(text)) from None
    return value, end


def _object(text: str, at: int, into: dict[str, Any]) -> int:
    at = _skip(text, at)
    if text[at : at + 1] == "}":
        return at + 1
    while True:
        at = _skip(text, at)
        if text[at : at + 1] != '"':
            raise _Stopped(at)
        name, at = _string(text, at)
        at = _skip(text, at)
        if text[at : at + 1] != ":":
            raise _Stopped(at)
        at = _value(text, at + 1, lambda value, name=name: into.__setitem__(name, value))
        at = _skip(text, at)
        if text[at : at + 1] == "}":
            return at + 1
        if text[at : at + 1] != ",":
            raise _Stopped(at)
        at += 1


def _array(text: str, at: int, into: list[Any]) -> int:
    at = _skip(text, at)
    if text[at : at + 1] == "]":
        return at + 1
    while True:
        arrived = len(into)
        try:
            at = _value(text, at, into.append)
        except _Stopped:
            del into[arrived:]  # half a record is a missing record
            raise
        at = _skip(text, at)
        if text[at : at + 1] == "]":
            return at + 1
        if text[at : at + 1] != ",":
            raise _Stopped(at)
        at += 1
