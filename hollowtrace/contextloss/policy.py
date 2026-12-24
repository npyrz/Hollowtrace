"""What your application is allowed to drop, and how records are matched."""

from __future__ import annotations

import tomllib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, get_args

from hollowtrace.contextloss.arguments import CHANGED, MISSING
from hollowtrace.contextloss.diff import Difference, KeyRule, canonical
from hollowtrace.contextloss.facts import normalize
from hollowtrace.contextloss.paths import KeyIs, Pattern, PatternError, Position

History = Literal["paired", "all", "first"]

_OMISSIONS = ("missing-field", "missing-record")
_REPLACEMENTS = ("changed-value", "changed-type", CHANGED)
_ADDITIONS = ("unexpected-field", "unexpected-record")
ALLOWABLE = (*_OMISSIONS, *_REPLACEMENTS, *_ADDITIONS, MISSING)


class PolicyError(ValueError):
    """A policy that cannot be used. Safe to print: policies are configuration."""


@dataclass(frozen=True, slots=True)
class Allow:
    """One intentional difference. Rules are narrow on purpose.

    * ``path`` names one place. There is no recursive wildcard.
    * ``reason`` is required and shown whenever the rule applies.
    * Changed values are only allowed with the exact ``replacement`` you expect.
    * Missing records need either a selector such as ``orders[order_id=12]`` or a ``limit``.
    """

    path: str
    reason: str
    code: str = "missing-field"
    tool: str | None = None
    replacement: Any = field(default=None, repr=False)
    limit: int | None = None
    pattern: Pattern = field(init=False, repr=False)

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "pattern", Pattern.parse(self.path))
        except PatternError as error:
            raise PolicyError(str(error)) from None
        if self.code not in ALLOWABLE:
            raise PolicyError(f"cannot allow {self.code!r}; choose one of {', '.join(ALLOWABLE)}")
        if not self.reason.strip():
            raise PolicyError(f"the rule for {self.path} needs a reason")
        if not self.pattern.selectors:
            raise PolicyError("a rule cannot allow changes to the whole result")
        if self.code in _REPLACEMENTS and self.replacement is None:
            raise PolicyError(
                f"the rule for {self.path} allows a changed value, so it needs the exact "
                'replacement, for example replacement = "[REDACTED]"'
            )
        picks_one = isinstance(self.pattern.selectors[-1], KeyIs | Position)
        if self.code == "missing-record" and self.limit is None and not picks_one:
            raise PolicyError(
                f"the rule for {self.path} would allow every record to go missing; "
                "select one, for example orders[order_id=12], or set a limit"
            )
        if self.limit is not None and self.limit < 1:
            raise PolicyError(f"the limit for {self.path} must be at least 1")

    def covers(self, difference: Difference, tool: str | None) -> bool:
        if self.code != difference.code or (self.tool is not None and self.tool != tool):
            return False
        if self.code in _REPLACEMENTS and canonical(self.replacement) != canonical(difference.sent):
            return False
        return self.pattern.matches(difference.path)

    def label(self) -> str:
        scope = f"{self.tool}:" if self.tool else ""
        return f"{self.code} {scope}{self.pattern.text}"


@dataclass(frozen=True, slots=True)
class Fact:
    """Something that must stay in the conversation, also after its history was summarized.

    ``name`` is shown in reports, ``text`` never is. Give several texts if any of them will do, for
    example ``Fact("no email", ["never email", "do not email"])``.
    """

    name: str
    text: str | Sequence[str] = field(repr=False)
    wanted: tuple[str, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise PolicyError("a fact needs a name")
        texts = (self.text,) if isinstance(self.text, str) else self.text
        if (
            not isinstance(texts, list | tuple)
            or not texts
            or not all(isinstance(text, str) and normalize(text) for text in texts)
        ):
            raise PolicyError(f"the fact {self.name} needs a text, or a list of texts")
        object.__setattr__(self, "wanted", tuple(map(normalize, texts)))


@dataclass(frozen=True, slots=True)
class ContextPolicy:
    """How to compare tool results with requests.

    ``keys`` maps an array path to the field, or fields, that identify a record.

    ``history`` says how long a result must stay in later requests of the same trace:

    * ``"paired"`` (default): while the tool call is present, its result must be too.
      Dropping an old call together with its result is noted but allowed.
    * ``"all"``: every later request must still carry every earlier result.
    * ``"first"``: only the first request after the result is checked.

    ``ignore_uncaptured`` accepts tool outputs whose raw result was never recorded. By default
    they make the run incomplete, because nothing can be said about them.

    ``facts`` must stay in every request after the first one that has them. The run is incomplete
    if no request left out a message with the fact, because then nothing was tested.
    """

    keys: Mapping[str, str | Sequence[str]] = field(default_factory=dict)
    allow: Sequence[Allow] = ()
    history: History = "paired"
    ignore_uncaptured: bool = False
    facts: Sequence[Fact] = ()
    key_rules: tuple[KeyRule, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.history not in get_args(History):
            raise PolicyError(f"history must be one of {', '.join(get_args(History))}")
        rules = []
        for path, names in self.keys.items():
            fields = (names,) if isinstance(names, str) else names
            if (
                not isinstance(fields, list | tuple)
                or not fields
                or not all(isinstance(name, str) and name for name in fields)
            ):
                raise PolicyError(f"the key for {path} must be a field name or a list of them")
            try:
                rules.append(KeyRule(Pattern.parse(path), tuple(fields)))
            except PatternError as error:
                raise PolicyError(str(error)) from None
        object.__setattr__(self, "key_rules", tuple(rules))
        names = [fact.name for fact in self.facts]
        if twice := sorted({name for name in names if names.count(name) > 1}):
            raise PolicyError(f"several facts are called {', '.join(twice)}")


def load_policy(path: Path) -> ContextPolicy:
    """Read the ``[contextloss]`` table of a TOML file."""
    try:
        with path.open("rb") as stream:
            document = tomllib.load(stream)
    except OSError as error:
        raise PolicyError(f"cannot read {path.name} ({type(error).__name__})") from None
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise PolicyError(f"{path.name} is not valid TOML: {error}") from None
    table = document.get("contextloss", {})
    if not isinstance(table, dict):
        raise PolicyError("[contextloss] must be a table")
    known = {"keys", "allow", "history", "ignore_uncaptured", "fact"}
    if unknown := sorted(set(table) - known):
        raise PolicyError(f"unknown settings in [contextloss]: {', '.join(unknown)}")
    rules = table.get("allow", [])
    if not isinstance(rules, list) or not all(isinstance(rule, dict) for rule in rules):
        raise PolicyError("use [[contextloss.allow]] for each rule")
    keys = table.get("keys", {})
    if not isinstance(keys, dict):
        raise PolicyError("[contextloss.keys] must be a table")
    ignore = table.get("ignore_uncaptured", False)
    if not isinstance(ignore, bool):
        raise PolicyError("ignore_uncaptured must be true or false")
    return ContextPolicy(
        keys=keys,
        allow=tuple(_rule(rule) for rule in rules),
        history=table.get("history", "paired"),
        ignore_uncaptured=ignore,
        facts=tuple(_facts(table.get("fact", []))),
    )


def _facts(tables: Any) -> Iterator[Fact]:
    if not isinstance(tables, list) or not all(isinstance(table, dict) for table in tables):
        raise PolicyError("use [[contextloss.fact]] for each fact")
    for table in tables:
        if set(table) != {"name", "text"}:
            raise PolicyError("[[contextloss.fact]] needs name and text, and nothing else")
        yield Fact(**table)


def _rule(table: dict[str, Any]) -> Allow:
    known = {"path", "reason", "code", "tool", "replacement", "limit"}
    if unknown := sorted(set(table) - known):
        raise PolicyError(f"unknown settings in [[contextloss.allow]]: {', '.join(unknown)}")
    if missing := sorted({"path", "reason"} - set(table)):
        raise PolicyError(f"[[contextloss.allow]] needs {' and '.join(missing)}")
    for name in ("path", "reason", "code", "tool"):
        if name in table and not isinstance(table[name], str):
            raise PolicyError(f"{name} in [[contextloss.allow]] must be text")
    if "limit" in table and (not isinstance(table["limit"], int) or table["limit"] is True):
        raise PolicyError("limit in [[contextloss.allow]] must be a whole number")
    return Allow(**table)
