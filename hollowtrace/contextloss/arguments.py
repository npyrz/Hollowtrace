"""ActionLoss: did the tool get the arguments that the model gave?

The left side is the model's call. The right side is what the function received. Applications
convert and add arguments all the time, so only two things count: an argument that never
arrived, and one that arrived with another value.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from hollowtrace.contextloss.decode import parse_container
from hollowtrace.contextloss.diff import Difference, KeyRule, canonical, compare, shape

MISSING = "missing-argument"
CHANGED = "changed-argument"
DEFAULT = "default"  # what a missing argument became, if the function has a default


@dataclass(frozen=True, slots=True)
class Received:
    """The arguments of one run, and what the recorder knows about the rest."""

    values: Mapping[str, Any] = field(default_factory=dict, repr=False)
    defaults: Mapping[str, Any] = field(default_factory=dict, repr=False)
    # Arguments that were passed but are not JSON. None if there may be more than are known.
    unrecorded: frozenset[str] | None = frozenset()


@dataclass(slots=True)
class ArgumentCheck:
    differences: list[Difference] = field(default_factory=list)
    # Missing here, but perhaps passed on in a way that cannot be told.
    unclear: list[Difference] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.differences and not self.unclear


def compare_arguments(
    given: Mapping[str, Any], received: Received, keys: Sequence[KeyRule] = ()
) -> ArgumentCheck:
    """Compare a call with a run that is known to belong to it."""
    check = ArgumentCheck()
    values = _unpacked(given, received.values)
    others = [value for name, value in values.items() if name not in given]
    for name, value in given.items():
        if name in values:
            check.differences += _compare_one(name, value, values[name], keys)
            continue
        default = name in received.defaults
        if value is None or (default and same_value(value, received.defaults[name])):
            continue  # not given, or it makes no difference
        gone = Difference(MISSING, (name,), shape(value), DEFAULT if default else None)
        hidden = received.unrecorded is None or name in received.unrecorded
        if hidden or any(same_value(value, other) for other in others):
            check.unclear.append(gone)
        else:
            check.differences.append(gone)
    return check


def overlap(given: Mapping[str, Any], received: Received) -> int:
    """How many arguments arrived as they were given."""
    values = _unpacked(given, received.values)
    return sum(name in values and same_value(v, values[name]) for name, v in given.items())


def _unpacked(given: Mapping[str, Any], values: Mapping[str, Any]) -> Mapping[str, Any]:
    """The arguments themselves, if the function takes them all as one object or as JSON text."""
    if any(name in values for name in given):
        return values
    objects = [parse_container(v) if isinstance(v, str) else v for v in values.values()]
    fitting = [v for v in objects if isinstance(v, dict) and any(name in v for name in given)]
    return fitting[0] if len(fitting) == 1 else values


def _compare_one(name: str, given: Any, got: Any, keys: Sequence[KeyRule]) -> list[Difference]:
    comparison = compare({name: given}, {name: _aligned(given, got)}, keys)
    found = []
    for difference in comparison.differences:
        if difference.code == "unexpected-field":
            continue  # such as a default that a schema fills in
        if difference.code in ("missing-field", "missing-record"):
            found.append(replace(difference, code=MISSING))
        elif difference.code == "unexpected-record":
            # Which one is extra does not matter: the list is not the one that the model gave.
            path = difference.path[:-1]
            found.append(Difference(CHANGED, path, "array", "longer array", sent=got))
        else:
            found.append(replace(difference, code=CHANGED))
    found += [Difference(CHANGED, a.path, "array", "array") for a in comparison.ambiguities]
    return list({difference.identity: difference for difference in found}.values())


def _aligned(given: Any, got: Any) -> Any:
    """What arrived, with every harmless conversion undone."""
    if same_value(given, got):
        return given
    if isinstance(given, dict | list) and isinstance(got, str):
        got = _parsed(got)
    if isinstance(given, dict) and isinstance(got, dict):
        dropped = {name: None for name, value in given.items() if value is None}
        return dropped | {n: _aligned(given[n], v) if n in given else v for n, v in got.items()}
    if isinstance(given, list) and isinstance(got, list):
        if len(given) == len(got):
            return [_aligned(one, other) for one, other in zip(given, got, strict=True)]
        return [next((one for one in given if same_value(one, item)), item) for item in got]
    return got


def _parsed(text: str) -> Any:
    value = parse_container(text)
    return text if value is None else value


def same_value(one: Any, other: Any) -> bool:
    """Equal, or equal once a framework turned ``"5"`` into ``5`` or a text into a date."""
    if canonical(one) == canonical(other):
        return True
    if isinstance(one, str) and isinstance(other, dict | list):
        return canonical(_parsed(one)) == canonical(other)
    if isinstance(other, str) and isinstance(one, dict | list):
        return canonical(_parsed(other)) == canonical(one)
    simple = (str, int, float)
    if not isinstance(one, simple) or not isinstance(other, simple):
        return False
    if str(one).casefold() == str(other).casefold():
        return True
    if isinstance(one, str) and isinstance(other, str):
        return one.replace("\\", "/") == other.replace("\\", "/") or _same_time(one, other)
    if isinstance(one, bool) or isinstance(other, bool):
        return False
    if any(re.match(r"[+-]?0\d", str(value)) for value in (one, other)):
        return False  # "007" may be a code, and 7 is another one
    try:
        return Decimal(str(one)) == Decimal(str(other))
    except InvalidOperation:
        return False


def _same_time(one: str, other: str) -> bool:
    try:
        return datetime.fromisoformat(one) == datetime.fromisoformat(other)
    except ValueError:
        return False
