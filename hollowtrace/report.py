"""The report shared by both checks: findings, exit codes and versioned JSON.

Nothing here knows how a check works. A check hands over findings (confirmed policy
violations) and errors (reasons the check could not finish), and this module decides the
status, the exit code and what is safe to print.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

SCHEMA_VERSION = 1

EXIT_CLEAN = 0
EXIT_VIOLATION = 1
EXIT_INCOMPLETE = 2

Status = Literal["clean", "violation", "incomplete"]


@dataclass(frozen=True, slots=True)
class Instance:
    """One affected place inside a finding.

    ``key`` holds record key values, such as ``{"order_id": 87}``. Those come from your data,
    so they stay out of ``repr`` and out of default reports. ``path`` never contains them.
    """

    path: str
    key: Mapping[str, Any] | None = field(default=None, repr=False)
    revealed_path: str | None = field(default=None, repr=False)

    def to_dict(self, *, show_keys: bool = False) -> dict[str, Any]:
        if not show_keys:
            return {"path": self.path}
        shown: dict[str, Any] = {"path": self.revealed_path or self.path}
        if self.key is not None:
            shown["key"] = dict(self.key)
        return shown


@dataclass(frozen=True, slots=True)
class Finding:
    """A confirmed policy violation, with enough structure to act on it."""

    code: str
    message: str
    fix: str
    count: int = 1
    where: Mapping[str, Any] = field(default_factory=dict)
    instances: tuple[Instance, ...] = ()

    def to_dict(self, *, show_keys: bool = False) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "fix": self.fix,
            "count": self.count,
            "where": dict(self.where),
            "instances": [item.to_dict(show_keys=show_keys) for item in self.instances],
        }


@dataclass(frozen=True, slots=True)
class Suppressed:
    """A finding that a rule in your policy allows. It stays visible in every report."""

    rule: str
    reason: str
    finding: Finding

    def to_dict(self, *, show_keys: bool = False) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "reason": self.reason,
            "finding": self.finding.to_dict(show_keys=show_keys),
        }


@dataclass(frozen=True, slots=True)
class Problem:
    """A reason the check could not finish. Any problem makes the run incomplete."""

    code: str
    message: str
    fix: str
    where: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "fix": self.fix,
            "where": dict(self.where),
        }


@dataclass(frozen=True, slots=True)
class Note:
    """Something worth knowing that does not affect the result."""

    code: str
    message: str
    where: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "where": dict(self.where)}


class CheckFailed(AssertionError):
    """Raised by :meth:`Report.require_clean`. The message contains no raw values."""

    def __init__(self, report: Report) -> None:
        self.report = report
        lines = [f"{report.check} on {report.target}: {report.status}"]
        lines += [f"  [{f.code}] {f.message}" for f in report.findings]
        lines += [f"  [{e.code}] {e.message}" for e in report.errors]
        super().__init__("\n".join(lines))


@dataclass(frozen=True, slots=True)
class Report:
    """The outcome of one check."""

    check: str
    target: str
    findings: tuple[Finding, ...] = ()
    errors: tuple[Problem, ...] = ()
    suppressed: tuple[Suppressed, ...] = ()
    notes: tuple[Note, ...] = ()
    details: Mapping[str, Any] = field(default_factory=dict)

    @property
    def status(self) -> Status:
        """``incomplete`` wins over ``violation``; both lists are always kept."""
        if self.errors:
            return "incomplete"
        return "violation" if self.findings else "clean"

    @property
    def exit_code(self) -> int:
        return {
            "clean": EXIT_CLEAN,
            "violation": EXIT_VIOLATION,
            "incomplete": EXIT_INCOMPLETE,
        }[self.status]

    @property
    def ok(self) -> bool:
        return self.status == "clean"

    def require_clean(self) -> Report:
        """Raise :class:`CheckFailed` unless the check finished and found nothing."""
        if not self.ok:
            raise CheckFailed(self)
        return self

    def to_dict(self, *, show_keys: bool = False) -> dict[str, Any]:
        from hollowtrace import __version__

        return {
            "schema_version": SCHEMA_VERSION,
            "hollowtrace_version": __version__,
            "check": self.check,
            "target": self.target,
            "status": self.status,
            "exit_code": self.exit_code,
            "findings": [f.to_dict(show_keys=show_keys) for f in self.findings],
            "errors": [e.to_dict() for e in self.errors],
            "suppressed": [s.to_dict(show_keys=show_keys) for s in self.suppressed],
            "notes": [n.to_dict() for n in self.notes],
            "details": dict(self.details),
        }

    def to_json(self, *, show_keys: bool = False, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(show_keys=show_keys), indent=indent)


def plural(count: int, singular: str, many: str | None = None) -> str:
    """Return ``"1 record"`` or ``"60 records"``."""
    return f"{count} {singular if count == 1 else many or singular + 's'}"


def listed(items: Sequence[str], limit: int = 6) -> str:
    """Join names for a sentence, shortening long lists."""
    if len(items) <= limit:
        return ", ".join(items)
    return f"{', '.join(items[:limit])} and {len(items) - limit} more"
