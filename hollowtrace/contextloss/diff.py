"""Compare two JSON values and say exactly what is missing, added, changed or retyped.

The left side is what the tool returned. The right side is what the request carried. Arrays
of records are matched by key so that a reordered list is not a loss and a missing record
counts once however many fields it had.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from hollowtrace.contextloss.paths import Item, Path, Pattern, generalize

_EXACT_KEY_NAMES = ("id", "_id", "uuid", "guid", "key", "sku")
_KEY_SUFFIX = re.compile(r"(?:_id|_key|_uuid|_number|Id|ID|Key|Uuid|Number)\Z")


@dataclass(frozen=True, slots=True)
class Difference:
    """One difference at one place. ``sent`` is only used to match redaction rules."""

    code: str
    path: Path
    before: str | None = None
    after: str | None = None
    total: int | None = None
    sent: Any = field(default=None, repr=False, compare=False)

    @property
    def identity(self) -> tuple[str, Path]:
        return self.code, self.path


@dataclass(frozen=True, slots=True)
class Ambiguity:
    """Records that cannot be paired without guessing."""

    path: Path
    unpaired_before: int
    unpaired_after: int
    key: tuple[str, ...] | None


@dataclass(slots=True)
class Comparison:
    differences: list[Difference] = field(default_factory=list)
    ambiguities: list[Ambiguity] = field(default_factory=list)
    reordered: set[str] = field(default_factory=set)
    duplicate_keys: set[str] = field(default_factory=set)
    paired_by_position: set[str] = field(default_factory=set)
    matched_by: dict[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class KeyRule:
    pattern: Pattern
    fields: tuple[str, ...]


def compare(before: Any, after: Any, keys: Sequence[KeyRule] = ()) -> Comparison:
    """Compare a tool result with what the request carried."""
    result = Comparison()
    _compare(before, after, (), keys, result)
    return result


def type_name(value: Any) -> str:
    """JSON type of a value. JSON has one number type, so ``1`` and ``1.0`` agree."""
    match value:
        case None:
            return "null"
        case bool():
            return "boolean"
        case int() | float():
            return "number"
        case str():
            return "string"
        case list():
            return "array"
        case dict():
            return "object"
    raise TypeError(f"not a JSON value: {type(value).__name__}")


def shape(value: Any) -> str:
    """Describe a value without showing it. Emptiness is visible, contents are not."""
    if value in ("", [], {}) and not isinstance(value, bool | int | float):
        return f"empty {type_name(value)}"
    return type_name(value)


def canonical(value: Any) -> str:
    """A string that is equal for equal JSON values, whatever the member order."""
    return json.dumps(_normal(value), sort_keys=True, separators=(",", ":"))


def _normal(value: Any) -> Any:
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, list):
        return [_normal(item) for item in value]
    if isinstance(value, dict):
        return {name: _normal(item) for name, item in value.items()}
    return value


def _compare(before: Any, after: Any, path: Path, keys: Sequence[KeyRule], out: Comparison) -> None:
    kind, other = type_name(before), type_name(after)
    if kind != other:
        out.differences.append(
            Difference("changed-type", path, shape(before), shape(after), sent=after)
        )
    elif kind == "object":
        _compare_objects(before, after, path, keys, out)
    elif kind == "array":
        _compare_arrays(before, after, path, keys, out)
    elif canonical(before) != canonical(after):
        out.differences.append(
            Difference("changed-value", path, shape(before), shape(after), sent=after)
        )


def _compare_objects(
    before: dict[str, Any],
    after: dict[str, Any],
    path: Path,
    keys: Sequence[KeyRule],
    out: Comparison,
) -> None:
    for name, value in before.items():
        if name in after:
            _compare(value, after[name], (*path, name), keys, out)
        else:
            out.differences.append(Difference("missing-field", (*path, name), before=shape(value)))
    for name, value in after.items():
        if name not in before:
            out.differences.append(
                Difference("unexpected-field", (*path, name), after=shape(value), sent=value)
            )


@dataclass(frozen=True, slots=True)
class _Element:
    """An array element with everything matching needs, computed once."""

    position: int
    value: Any
    text: str
    key_values: Mapping[str, Any] | None

    @property
    def item(self) -> Item:
        return Item(self.position, self.key_values)


@dataclass(slots=True)
class _Matching:
    pairs: list[tuple[_Element, _Element]] = field(default_factory=list)
    missing: list[_Element] = field(default_factory=list)
    added: list[_Element] = field(default_factory=list)
    unclear_before: list[_Element] = field(default_factory=list)
    unclear_after: list[_Element] = field(default_factory=list)
    by_position: bool = False
    duplicates: bool = False


def _compare_arrays(
    before: list[Any],
    after: list[Any],
    path: Path,
    keys: Sequence[KeyRule],
    out: Comparison,
) -> None:
    configured = next((rule.fields for rule in keys if rule.pattern.matches(path)), None)
    key = configured or _detect_key(before, after, path)
    where = generalize(path)
    match = _match(before, after, key, configured is not None)
    if key:
        out.matched_by[where] = key
    if match.duplicates:
        out.duplicate_keys.add(where)
    if match.by_position:
        out.paired_by_position.add(where)

    for one, two in match.pairs:
        _compare(one.value, two.value, (*path, one.item), keys, out)
    for gone in match.missing:
        out.differences.append(
            Difference(
                "missing-record", (*path, gone.item), before=shape(gone.value), total=len(before)
            )
        )
    for extra in match.added:
        out.differences.append(
            Difference(
                "unexpected-record",
                (*path, extra.item),
                after=shape(extra.value),
                total=len(after),
                sent=extra.value,
            )
        )
    if match.unclear_before or match.unclear_after:
        _report_unclear(match, path, len(before), len(after), configured, out)

    order = [two.position for _, two in match.pairs]
    if order != sorted(order):
        out.reordered.add(where)


def _report_unclear(
    match: _Matching,
    path: Path,
    total_before: int,
    total_after: int,
    configured: tuple[str, ...] | None,
    out: Comparison,
) -> None:
    """Expose records that cannot be paired, and count the losses that are certain anyway."""
    gone, extra = len(match.unclear_before), len(match.unclear_after)
    out.ambiguities.append(Ambiguity(path, gone, extra, configured))
    for number in range(gone - extra):
        out.differences.append(
            Difference("missing-record", (*path, Item(-1 - number)), total=total_before)
        )
    for number in range(extra - gone):
        out.differences.append(
            Difference("unexpected-record", (*path, Item(-1 - number)), total=total_after)
        )


def _elements(values: list[Any], key: tuple[str, ...] | None) -> list[_Element]:
    return [
        _Element(
            position,
            value,
            canonical(value),
            {name: value[name] for name in key}
            if key and isinstance(value, dict) and all(name in value for name in key)
            else None,
        )
        for position, value in enumerate(values)
    ]


def _match(
    before: list[Any], after: list[Any], key: tuple[str, ...] | None, configured: bool
) -> _Matching:
    """Pair elements by key, then by exact value, and only then by weaker evidence."""
    match = _Matching()
    left_groups, right_groups = _group(before, key), _group(after, key)

    for group_key in [*left_groups, *(k for k in right_groups if k not in left_groups)]:
        if group_key is None:
            continue
        left, right = left_groups.get(group_key, []), right_groups.get(group_key, [])
        match.duplicates |= len(left) > 1
        if len(left) != 1 or len(right) != 1:
            pairs, left, right = _exact(left, right)
            match.pairs += pairs
        if len(left) == len(right) == 1:
            match.pairs.append((left[0], right[0]))
        elif left and right:
            match.unclear_before += left
            match.unclear_after += right
        else:
            match.missing += left
            match.added += right

    pairs, left, right = _exact(left_groups.get(None, []), right_groups.get(None, []))
    match.pairs += pairs
    if configured and right and not left:
        # Records arrived without their key. Pair them by the fields that did survive.
        pairs, match.missing, right = _by_surviving_fields(match.missing, right)
        match.pairs += pairs
        if right and match.missing:
            match.unclear_before, match.missing = match.unclear_before + match.missing, []
            match.unclear_after += right
        else:
            match.added += right
    elif not left or not right:
        match.missing += left
        match.added += right
    elif len(left) == len(right) and (not configured) and len(before) == len(after):
        match.pairs += zip(left, right, strict=True)
        match.by_position = any(isinstance(e.value, dict) for e in left)
    elif any(isinstance(e.value, dict | list) for e in [*left, *right]):
        match.unclear_before += left
        match.unclear_after += right
    else:
        match.missing += left
        match.added += right

    match.pairs.sort(key=lambda pair: pair[0].position)
    match.missing.sort(key=lambda element: element.position)
    match.added.sort(key=lambda element: element.position)
    return match


def _group(
    values: list[Any], key: tuple[str, ...] | None
) -> dict[tuple[str, ...] | None, list[_Element]]:
    groups: dict[tuple[str, ...] | None, list[_Element]] = defaultdict(list)
    for element in _elements(values, key):
        values_of_key = element.key_values
        groups[
            tuple(canonical(v) for v in values_of_key.values()) if values_of_key else None
        ].append(element)
    return groups


def _exact(
    left: list[_Element], right: list[_Element]
) -> tuple[list[tuple[_Element, _Element]], list[_Element], list[_Element]]:
    """Pair equal elements in order. Returns the pairs and what is left on each side."""
    waiting: dict[str, list[_Element]] = defaultdict(list)
    for element in reversed(right):
        waiting[element.text].append(element)
    pairs, left_over = [], []
    for element in left:
        if waiting[element.text]:
            pairs.append((element, waiting[element.text].pop()))
        else:
            left_over.append(element)
    right_over = sorted((e for rest in waiting.values() for e in rest), key=lambda e: e.position)
    return pairs, left_over, right_over


def _by_surviving_fields(
    left: list[_Element], right: list[_Element]
) -> tuple[list[tuple[_Element, _Element]], list[_Element], list[_Element]]:
    """Pair keyless records with the only raw record that agrees on every field they kept."""
    if len(left) * len(right) > 250_000:
        return [], left, right

    def agrees(raw: _Element, sent: _Element) -> bool:
        return (
            isinstance(raw.value, dict)
            and isinstance(sent.value, dict)
            and bool(sent.value)
            and all(
                name in raw.value and canonical(raw.value[name]) == canonical(value)
                for name, value in sent.value.items()
            )
        )

    options = {sent.position: [raw for raw in left if agrees(raw, sent)] for sent in right}
    claims: dict[int, int] = defaultdict(int)
    for found in options.values():
        for raw in found:
            claims[raw.position] += 1
    pairs = [
        (options[sent.position][0], sent)
        for sent in right
        if len(options[sent.position]) == 1 and claims[options[sent.position][0].position] == 1
    ]
    used_left = {raw.position for raw, _ in pairs}
    used_right = {sent.position for _, sent in pairs}
    return (
        pairs,
        [raw for raw in left if raw.position not in used_left],
        [sent for sent in right if sent.position not in used_right],
    )


def _detect_key(before: list[Any], after: list[Any], path: Path) -> tuple[str, ...] | None:
    """Find an identifier field that every record has and that is unique in the tool result."""
    if len(before) < 2 or not all(isinstance(record, dict) for record in [*before, *after]):
        return None
    candidates = [
        name
        for name in before[0]
        if (name in _EXACT_KEY_NAMES or _KEY_SUFFIX.search(name))
        and all(isinstance(r.get(name), str | int) for r in before)
        and all(name in r for r in after)
        and len({canonical(r[name]) for r in before}) == len(before)
    ]
    if not candidates:
        return None
    owner = next((step for step in reversed(path) if isinstance(step, str)), "").lower()

    def rank(name: str) -> tuple[bool, bool]:
        stem = _KEY_SUFFIX.sub("", name).lower().replace("_", "")
        belongs = bool(stem) and owner.replace("_", "").startswith(stem.rstrip("y"))
        return name not in _EXACT_KEY_NAMES, not belongs

    return (min(candidates, key=rank),)
