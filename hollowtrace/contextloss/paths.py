"""Structured paths into JSON, how they print, and the patterns that select them.

A path is a tuple of member names and :class:`Item` steps. Printing masks anything that may
be data rather than schema: record key values always, and member names that look like
identifiers or free text (an object keyed by e-mail address, for example).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, TypeAlias

HIDDEN = "<hidden>"

_SCHEMA_NAME = re.compile(r"[A-Za-z_$][A-Za-z0-9_$.\- ]{0,47}\Z")
_LOOKS_LIKE_DATA = re.compile(r"\d{4}")
_BARE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_\-]*\Z")


@dataclass(frozen=True, slots=True)
class Item:
    """One array element: its position and, when records are matched by key, its key.

    A negative position means the element is known to be missing but not which one it was.
    """

    position: int
    key: Mapping[str, Any] | None = field(default=None, compare=False, repr=False)


Step: TypeAlias = str | Item
Path: TypeAlias = tuple[Step, ...]


def is_schema_name(name: str) -> bool:
    """Whether a member name reads like a field name rather than a value used as a key."""
    return bool(_SCHEMA_NAME.match(name)) and not _LOOKS_LIKE_DATA.search(name)


def _member(name: str) -> str:
    if name == HIDDEN:
        return f".{HIDDEN}"
    return f".{name}" if _BARE_NAME.match(name) else f"[{json.dumps(name)}]"


def show(path: Path, *, reveal: bool = False) -> str:
    """Print a concrete path such as ``$.orders[86].status``."""
    parts = ["$"]
    for step in path:
        if isinstance(step, Item):
            parts.append(f"[{step.position}]" if step.position >= 0 else "[?]")
        else:
            parts.append(_member(step if reveal or is_schema_name(step) else HIDDEN))
    return "".join(parts)


def generalize(path: Path) -> str:
    """Print a path with every position replaced by ``*`` so equal places group together."""
    parts = ["$"]
    for step in path:
        if isinstance(step, Item):
            parts.append("[*]")
        else:
            parts.append(_member(step if is_schema_name(step) else HIDDEN))
    return "".join(parts)


def innermost_key(path: Path) -> Mapping[str, Any] | None:
    """The key of the deepest keyed record on the path."""
    for step in reversed(path):
        if isinstance(step, Item) and step.key is not None:
            return step.key
    return None


class PatternError(ValueError):
    """A path pattern that could not be parsed. Safe to print: patterns are configuration."""


@dataclass(frozen=True, slots=True)
class AnyItem:
    """``[*]``"""


@dataclass(frozen=True, slots=True)
class Position:
    """``[3]``"""

    position: int


@dataclass(frozen=True, slots=True)
class KeyIs:
    """``[order_id=87]``"""

    field: str
    value: str


Selector: TypeAlias = str | AnyItem | Position | KeyIs

_TOKEN = re.compile(
    r"""
      \[\*\]                                   (?P<any>)
    | \[(?P<index>\d+)\]
    | \[(?P<quoted>"(?:[^"\\]|\\.)*")\]
    | \[(?P<kfield>[^=\[\]"]+)=(?P<kvalue>[^\]]*)\]
    | \.?(?P<name>[^.\[\]*\s][^.\[\]*]*)
    """,
    re.VERBOSE,
)


@dataclass(frozen=True, slots=True)
class Pattern:
    """A parsed path pattern. ``$.`` at the start is optional."""

    text: str
    selectors: tuple[Selector, ...]

    @classmethod
    def parse(cls, text: str) -> Pattern:
        body = text.strip()
        if body.startswith("$"):
            body = body[1:]
        selectors: list[Selector] = []
        at = 0
        while at < len(body):
            found = _TOKEN.match(body, at)
            if not found or (body[at] == "." and at + 1 >= len(body)):
                raise PatternError(
                    f"cannot read path {text!r} at character {at + 1}. "
                    "Use names, [*], [3] or [field=value], for example orders[*].status"
                )
            if found["any"] is not None:
                selectors.append(AnyItem())
            elif found["index"] is not None:
                selectors.append(Position(int(found["index"])))
            elif found["quoted"] is not None:
                selectors.append(str(json.loads(found["quoted"])))
            elif found["kfield"] is not None:
                selectors.append(KeyIs(found["kfield"].strip(), found["kvalue"].strip()))
            else:
                selectors.append(found["name"])
            at = found.end()
        canonical = "$" + "".join(_show_selector(s) for s in selectors)
        return cls(canonical, tuple(selectors))

    def matches(self, path: Path) -> bool:
        return len(self.selectors) == len(path) and all(
            _selects(selector, step) for selector, step in zip(self.selectors, path, strict=True)
        )


def _show_selector(selector: Selector) -> str:
    match selector:
        case AnyItem():
            return "[*]"
        case Position(position):
            return f"[{position}]"
        case KeyIs(name, value):
            return f"[{name}={value}]"
        case str():
            return _member(selector)


def _selects(selector: Selector, step: Step) -> bool:
    match selector:
        case str():
            return selector == step
        case AnyItem():
            return isinstance(step, Item)
        case Position(position):
            return isinstance(step, Item) and step.position == position
        case KeyIs(name, value):
            if not isinstance(step, Item) or step.key is None or name not in step.key:
                return False
            actual = step.key[name]
            text = actual if isinstance(actual, str) else json.dumps(actual)
            return text == value
