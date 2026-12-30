"""Show a report on the page of a GitHub Actions run, which may be public.

It holds less than the log does: no record keys even with ``--show-keys``, no trace or call
IDs, no parameters of tests, and nothing quoted from a policy or a command line.
"""

from __future__ import annotations

import html
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from hollowtrace.report import Finding, Problem, Report, plural
from hollowtrace.terminal import printable

VARIABLE = "GITHUB_STEP_SUMMARY"
MOST_ROWS = 50  # GitHub drops the whole summary of a step above 1 MiB

_NAMES = {"contextloss": "ContextLoss", "ghostmemory": "GhostMemory", "mcp": "MCP"}


def write_summary(report: Report) -> bool:
    """Add a report to the summary of this GitHub Actions step.

    Returns False outside of GitHub Actions, where there is no summary to write to.
    """
    if not (file := os.environ.get(VARIABLE)):
        return False
    with Path(file).open("a", encoding="utf-8", newline="\n") as out:
        out.write(summary(report))
    return True


def summary(report: Report) -> str:
    """The report as Markdown. The table is HTML, so nothing in it is read as Markdown."""
    lines = [f"### {_headline(report)}", "", f"<p><code>{_text(_target(report))}</code></p>"]
    rows = _rows(report)
    if rows:
        lines += ["<table>", "<tr><th>Code</th><th>What</th><th>Where</th><th>Fix</th></tr>"]
        for item in rows[:MOST_ROWS]:
            message, fix = _said(item)
            where = "<br>".join(f"<code>{_text(part)}</code>" for part in _places(item.where))
            cells = (f"<code>{_text(item.code)}</code>", _text(message), where, _text(fix))
            lines.append(f"<tr>{''.join(f'<td>{cell}</td>' for cell in cells)}</tr>")
        lines.append("</table>")
    lines.append("")
    if len(rows) > MOST_ROWS:
        lines += [f"{len(rows) - MOST_ROWS} more in the log.", ""]
    if report.suppressed:
        lines += [f"{plural(len(report.suppressed), 'difference')} allowed by the policy.", ""]
    return "\n".join(lines) + "\n"


def annotation(report: Report) -> str | None:
    """The command that shows a failed check next to the pull request, or None if it passed."""
    if report.ok:
        return None
    lines = [f"{item.code}: {printable(_said(item)[0])}" for item in _rows(report)]
    if len(lines) > 10:
        lines[10:] = [f"and {len(lines) - 10} more"]
    properties = {"title": f"Hollowtrace, {_headline(report)}"}
    if file := _repository_file(report.target):
        properties = {"file": file, **properties}
    given = ",".join(f"{name}={_property(value)}" for name, value in properties.items())
    return f"::error {given}::{_data(chr(10).join(lines))}"


def _rows(report: Report) -> list[Finding | Problem]:
    return [*report.findings, *report.errors]


def _headline(report: Report) -> str:
    name = _NAMES.get(report.check, report.check)
    if report.ok:
        return f"{name}: clean"
    counts = [plural(len(report.findings), "violation")] if report.findings else []
    if report.errors:
        counts.append(f"incomplete with {plural(len(report.errors), 'error')}")
    return f"{name}: {', '.join(counts)}"


def _target(report: Report) -> str:
    """A pytest ID ends with the test's parameters, and those are values."""
    file, separator, test = report.target.partition("::")
    return f"{file}{separator}{test.partition('[')[0]}"


def _said(item: Finding | Problem) -> tuple[str, str]:
    if item.code.startswith("invalid-"):
        return "The command, policy, function or file cannot be used", "The log says why."
    if item.code == "wrong-result":  # its message names the other call
        return "The request sends the result of another call under this call", item.fix
    return item.message, item.fix


def _places(where: Mapping[str, Any]) -> list[str]:
    places = [str(where[name]) for name in ("tool", "path", "scenario", "event") if name in where]
    if step := where.get("transition"):
        places.append(f"{step['last_intact']} → {step['first_changed']}")
    return places


def _repository_file(target: str) -> str | None:
    """The checked file as GitHub knows it, if the target names one inside the repository."""
    name = re.split(r"::|:(?=\w+$)", target)[0]
    root = os.environ.get("GITHUB_WORKSPACE")
    if not root or not name.endswith(".py"):
        return None
    path = Path(name).resolve()
    known = path.is_file() and path.is_relative_to(Path(root).resolve())
    return path.relative_to(Path(root).resolve()).as_posix() if known else None


def _text(value: str) -> str:
    """One line for HTML. An empty line would end the table."""
    line = " ".join(printable(value).split())
    return html.escape(line if len(line) <= 300 else f"{line[:299]}…")


def _data(value: str) -> str:
    return value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _property(value: str) -> str:
    return _data(value).replace(":", "%3A").replace(",", "%2C")
