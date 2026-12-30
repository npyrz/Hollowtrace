"""Turn a report into a few readable lines."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from hollowtrace.report import Finding, Instance, Note, Problem, Report, Suppressed, plural
from hollowtrace.terminal import Terminal, printable

_TITLES = {"contextloss": "ContextLoss", "ghostmemory": "GhostMemory", "mcp": "MCP"}
_KEPT = {"reset": "everything was erased", "separate-users": "nobody found another user's memory"}
_POSITION = re.compile(r"\[(\d+)\]")


def render(report: Report, terminal: Terminal, *, show_keys: bool = False) -> str:
    """The complete terminal output for one report."""
    title = _TITLES.get(report.check, report.check)
    blocks = [f"{terminal.bold(title)}  {terminal.dim(printable(report.target))}"]
    if report.check == "mcp":
        for item in report.findings:
            blocks.append(
                f"  {terminal.red(terminal.sign('bad'))} {printable(item.message)}  "
                f"{terminal.dim(item.code)}\n"
                + terminal.labelled("where", _place(item.where))
                + "\n"
                + terminal.labelled("fix", item.fix)
            )
        blocks += [problem(error, terminal) for error in report.errors]
        if tools := report.details.get("tools"):
            blocks.append(terminal.labelled("tools", ", ".join(tools)))
    elif report.check == "ghostmemory":
        blocks += _scenarios(report, terminal)
    else:
        blocks += [finding(item, terminal, show_keys=show_keys) for item in report.findings]
        blocks += [problem(item, terminal) for item in report.errors]
    blocks += [_suppressed(item, terminal) for item in report.suppressed]
    if report.notes:
        blocks.append("\n".join(_note(item, terminal) for item in report.notes))
    if report.ok:
        blocks.insert(1, _clean_line(report, terminal))
    blocks.append(_verdict(report, terminal))
    return "\n\n".join(blocks) + "\n"


def finding(item: Finding, terminal: Terminal, *, show_keys: bool = False) -> str:
    """One ContextLoss finding."""
    where = item.where
    if "facts" in where:
        return _lost_facts(item, terminal)
    call = f"{where['tool']} ({where['call_id']})"
    if where.get("trace_id") not in (None, "default"):
        call += f" in trace {where['trace_id']}"
    lines = [
        f"  {terminal.red(terminal.sign('bad'))} {terminal.bold(printable(item.message))}  "
        f"{terminal.dim(item.code)}",
        terminal.labelled("tool", call),
        terminal.labelled("path", where["path"]),
        terminal.labelled("lost", _transition(where)),
    ]
    if which := describe_instances(item.instances, terminal, show_keys=show_keys):
        lines.append(terminal.labelled("which", which))
    lines.append(terminal.labelled("fix", item.fix))
    return "\n".join(lines)


def _lost_facts(item: Finding, terminal: Terminal) -> str:
    where = item.where
    names = ", ".join(where["facts"])
    if where.get("trace_id") not in (None, "default"):
        names += f" in trace {where['trace_id']}"
    return "\n".join(
        [
            f"  {terminal.red(terminal.sign('bad'))} {terminal.bold(printable(item.message))}  "
            f"{terminal.dim(item.code)}",
            terminal.labelled("facts", names),
            terminal.labelled("lost", _transition(where)),
            terminal.labelled("fix", item.fix),
        ]
    )


def problem(item: Problem, terminal: Terminal) -> str:
    """One reason a check could not finish."""
    lines = [
        f"  {terminal.yellow(terminal.sign('unsure'))} {terminal.bold(printable(item.message))}  "
        f"{terminal.dim(item.code)}"
    ]
    place = _place(item.where)
    if place:
        lines.append(terminal.labelled("where", place))
    lines.append(terminal.labelled("fix", item.fix))
    return "\n".join(lines)


def timeline(scenario: Mapping[str, Any], terminal: Terminal) -> list[str]:
    """The steps of a scenario with what the probe saw after each one."""
    steps: Sequence[Mapping[str, Any]] = scenario["timeline"]
    width = max((len(step["event"]) for step in steps), default=0)
    verified = False
    lines = []
    for step in steps:
        target = step.get("target")
        if target is None:
            state = terminal.dim("not probed")
        elif step.get("leaked") == "found":
            state = terminal.red(f"{terminal.sign('found')} found by another user")
        elif "leaked" in step:
            state = f"{terminal.sign('found')} found by its user only"
            if target == "absent":
                state = f"{terminal.sign('absent')} not found by its user"
        elif target == "absent":
            verified = True
            state = f"{terminal.sign('absent')} absent"
        else:
            state = f"{terminal.sign('found')} found"
            if step["step"] == steps[-1]["step"] and scenario["outcome"] == "violation":
                verdict = "came back" if verified and not scenario["persisted"] else "never left"
                state = terminal.red(f"{state}   {terminal.sign('from')} {verdict}")
        if step.get("retained") == "absent" and scenario["scenario"] != "reset":
            shared = scenario["scenario"] == "shared-deletion"
            lost = "the other user's memory is gone" if shared else "control lost"
            state += terminal.yellow(f"  ({lost})")
        lines.append(
            f"    {terminal.dim(str(step['step']) + '.')} {step['event']:<{width}}  {state}"
        )
    return lines


def describe_instances(
    instances: Sequence[Instance], terminal: Terminal, *, show_keys: bool = False
) -> str:
    """Name the affected records by position, or by key when that was asked for."""
    if not instances or not any("[" in item.path for item in instances):
        return ""
    keys = [item.key for item in instances if item.key]
    if show_keys and len(keys) == len(instances):
        name = " + ".join(keys[0])
        values = [" / ".join(str(v) for v in key.values()) for key in keys]
        return f"{name} {_ranges(list(dict.fromkeys(values)), terminal)}"
    if any("[?]" in item.path for item in instances):
        return "cannot be told apart"
    found = [_POSITION.findall(item.path) for item in instances]
    if all(len(positions) == 1 for positions in found):
        text = f"positions {_ranges(list(dict.fromkeys(p[0] for p in found)), terminal)}"
    else:
        shown = [item.revealed_path or item.path if show_keys else item.path for item in instances]
        text = ", ".join(shown[:3]) + (f" and {len(shown) - 3} more" if len(shown) > 3 else "")
    if keys and not show_keys:
        text += f" (--show-keys prints {' + '.join(keys[0])})"
    return text


def _ranges(values: list[str], terminal: Terminal) -> str:
    """``["41", "42", "43", "50"]`` becomes ``41–43, 50``."""
    if all(value.isdecimal() and value.isascii() for value in values):
        numbers = sorted(int(value) for value in values)
        spans: list[list[int]] = []
        for number in numbers:
            if spans and number == spans[-1][1] + 1:
                spans[-1][1] = number
            else:
                spans.append([number, number])
        dash = terminal.sign("dash")
        values = [f"{a}{dash}{b}" if b > a else f"{a}" for a, b in spans]
    if len(values) > 6:
        return f"{', '.join(values[:6])} and {len(values) - 6} more"
    return ", ".join(values)


def _transition(where: Mapping[str, Any]) -> str:
    step = where["transition"]
    if step["last_intact"] == "model call":
        return "between the model's call and the tool"
    if step["stages_observed"] == 0 and step["last_intact"] == "tool result":
        text = f"between the tool result and {step['first_changed']}"
    else:
        text = f"after {step['last_intact']}, in {step['first_changed']}"
    later = where["requests"][1:]
    if later:
        text += f", and still in request {', '.join(map(str, later))}"
    if step["stages_observed"] == 0 and step["last_intact"] == "tool result":
        text += " (record stages to narrow this down)"
    return text


def _scenarios(report: Report, terminal: Terminal) -> list[str]:
    findings = {item.where["scenario"]: item for item in report.findings}
    problems = {item.where.get("scenario"): item for item in report.errors}
    scenarios = report.details.get("scenarios", ())
    width = max((len(scenario["scenario"]) for scenario in scenarios), default=0)
    blocks: list[str] = []
    follows_clean = False
    for scenario in scenarios:
        name = scenario["scenario"]
        found, unsure = findings.get(name), problems.pop(name, None)
        if scenario["outcome"] == "clean":
            line = _kept_deleted(scenario, terminal, width)
            if follows_clean:  # one line each needs no space in between
                blocks[-1] += f"\n{line}"
            else:
                blocks.append(line)
            follows_clean = True
            continue
        follows_clean = False
        lines = []
        if found:
            lines.append(
                f"  {terminal.red(terminal.sign('bad'))} {terminal.bold(name)}  {found.message}  "
                f"{terminal.dim(found.code)}"
            )
        else:
            lines.append(
                f"  {terminal.yellow(terminal.sign('unsure'))} {terminal.bold(name)}  inconclusive"
            )
        lines += timeline(scenario, terminal)
        if found:
            if sources := found.where.get("found_in"):
                place = f"{', '.join(sources)} via {found.where['retrieval_path']}"
                lines.append(terminal.labelled("found", place))
            lines.append(terminal.labelled("fix", found.fix))
        if unsure:
            lines += [
                terminal.labelled("why", f"{unsure.message} ({unsure.code})"),
                terminal.labelled("fix", unsure.fix),
            ]
        blocks.append("\n".join(lines))
    return blocks + [problem(item, terminal) for item in problems.values()]


def _kept_deleted(scenario: Mapping[str, Any], terminal: Terminal, width: int) -> str:
    probes = sum("target" in step for step in scenario["timeline"])
    name = scenario["scenario"]
    text = _KEPT.get(name, "stays deleted")
    padding = " " * (width - len(name))
    return (
        f"  {terminal.green(terminal.sign('ok'))} {terminal.bold(name)}{padding}  {text}  "
        f"{terminal.dim(f'{probes} probes')}"
    )


def _place(where: Mapping[str, Any]) -> str:
    parts = []
    if "fact" in where:
        parts.append(f"fact {where['fact']}")
    if "tool" in where:
        call = f" ({where['call_id']})" if "call_id" in where else ""
        parts.append(f"{where['tool']}{call}")
    elif "call_id" in where:
        parts.append(str(where["call_id"]))
    if "path" in where:
        parts.append(str(where["path"]))
    if "request" in where:
        parts.append(f"request {where['request']}")
    if where.get("trace_id") not in (None, "default"):
        parts.append(f"trace {where['trace_id']}")
    return ", ".join(parts)


def _suppressed(item: Suppressed, terminal: Terminal) -> str:
    return "\n".join(
        [
            f"  {terminal.dim(terminal.sign('dot'))} Allowed: {printable(item.finding.message)}  "
            f"{terminal.dim(item.finding.code)}",
            terminal.labelled("rule", item.rule),
            terminal.labelled("reason", item.reason),
        ]
    )


def _note(item: Note, terminal: Terminal) -> str:
    place = _place(item.where)
    text = f"{item.message}{f' [{place}]' if place else ''}"
    return terminal.labelled("note", text, indent=2, column=6)


def _clean_line(report: Report, terminal: Terminal) -> str:
    sign = terminal.green(terminal.sign("ok"))
    if report.check == "ghostmemory":
        names = {scenario["scenario"] for scenario in report.details.get("scenarios", ())}
        lines = ["Nothing that was deleted came back"] if names != {"separate-users"} else []
        if "separate-users" in names:
            lines.append("No user found the memory of another user")
        return "\n".join(f"  {sign} {line}" for line in lines)
    if report.check == "mcp":
        return f"  {sign} Tool definitions checked without calling any tools"
    checked = {
        "Every tool result arrived intact": ("comparisons", "comparison"),
        "Every argument reached its tool": ("arguments_compared", "call"),
        "Every fact stayed when the history got shorter": ("facts_checked", "fact"),
    }
    return "\n".join(
        f"  {sign} {text}  {terminal.dim(plural(count, unit))}"
        for text, (name, unit) in checked.items()
        if (count := report.details.get(name, 0))
    )


def _verdict(report: Report, terminal: Terminal) -> str:
    parts = [plural(len(report.findings), "violation"), plural(len(report.errors), "error")]
    if report.suppressed:
        parts.append(f"{len(report.suppressed)} allowed")
    paint = {"clean": terminal.green, "violation": terminal.red, "incomplete": terminal.yellow}
    return f"  {paint[report.status](report.status)}  {terminal.dim(', '.join(parts))}"
