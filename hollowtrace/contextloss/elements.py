"""Read a list that was sent one element at a time.

MCP servers send a list as one text block per element, and a string element travels without
quotes. Some agents then join the blocks with line breaks. The raw list says which strings to
expect. It never supplies a value that the text does not contain.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterator, Sequence
from typing import Any

from hollowtrace.contextloss.diff import canonical

_TEXT = object()


def read_elements(raw: list[Any], parts: Sequence[str]) -> list[Any] | None:
    """Return the elements found in ``parts``, or None if they do not look like a list."""
    strings = {item for item in raw if isinstance(item, str)}
    known = {canonical(item) for item in raw}
    pieces = list(parts) if len(parts) > 1 else list(_split(parts[0], strings))
    found: list[Any] = []
    recognized = False
    all_json = len(pieces) > 1
    for piece in pieces:
        expected = raw[len(found)] if len(found) < len(raw) else None
        value = _element(piece, expected, strings)
        if value is _TEXT:
            all_json = False
            if not strings:
                continue  # a heading, or a record that was cut in half
            value = piece
        recognized = recognized or canonical(value) in known
        found.append(value)
    return found if recognized or all_json else None


def _element(piece: str, expected: Any, strings: set[str]) -> Any:
    """Read one element. The text ``5`` is a number or a string, whichever the tool returned."""
    if piece == expected:
        return piece
    try:
        value = json.loads(piece)
    except (ValueError, RecursionError):
        return piece if piece in strings else _TEXT
    if piece in strings and canonical(value) != canonical(expected):
        return piece
    return value


def _split(text: str, strings: set[str]) -> Iterator[str]:
    """Split joined elements. A string or an indented object may span several lines."""
    by_first_line: dict[str, list[str]] = defaultdict(list)
    for item in sorted(strings, key=len, reverse=True):
        by_first_line[item.split("\n", 1)[0]].append(item)
    decoder = json.JSONDecoder()
    readable = True
    at = 0
    while at <= len(text):
        end = _line_end(text, at)
        line = text[at:end]
        for item in by_first_line.get(line, ()):
            if text.startswith(item, at) and _line_end(text, at + len(item)) == at + len(item):
                end = at + len(item)
                break
        else:
            if not line.strip():
                at = end + 1
                continue
            if readable and line.lstrip()[0] in "{[":
                try:
                    _, stop = decoder.raw_decode(text, at + len(line) - len(line.lstrip()))
                except (ValueError, RecursionError):
                    readable = False  # do not scan the rest again from every line
                else:
                    if not text[stop : _line_end(text, stop)].strip():
                        end = _line_end(text, stop)
        yield text[at:end]
        at = end + 1


def _line_end(text: str, at: int) -> int:
    end = text.find("\n", at)
    return len(text) if end < 0 else end
