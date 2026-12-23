"""The guided demo: reproduce two failures, apply two fixes, and check all four runs.

Everything printed is read from reports made by the public detectors. If a detector does not
see exactly what the scenario contains, the demo says so and exits with 2.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, TextIO

from hollowtrace import __version__
from hollowtrace.contextloss import ContextPolicy, ContextRecorder
from hollowtrace.demo import orders
from hollowtrace.demo.stores import ForgettingStore, LeakyStore
from hollowtrace.ghostmemory import check_memory
from hollowtrace.render import describe_instances, timeline
from hollowtrace.report import EXIT_CLEAN, EXIT_INCOMPLETE, SCHEMA_VERSION, Report
from hollowtrace.terminal import Terminal

Part = Literal["contextloss", "ghostmemory"]

_BAR_WIDTH = 20


@dataclass(frozen=True, slots=True)
class Act:
    """One run of the demo: what was checked and whether it showed what it should."""

    name: str
    report: Report
    as_expected: bool


def run_demo(part: Part | None, *, as_json: bool, stream: TextIO, command: str) -> int:
    """Run the demo and return its exit code. ``command`` is how to call the CLI."""
    terminal = Terminal.for_stream(stream)
    started = time.perf_counter()
    acts: list[Act] = []
    pages: list[str] = []
    parts: dict[Part, Callable[[Terminal], tuple[list[Act], str]]] = {
        "contextloss": _context_part,
        "ghostmemory": _memory_part,
    }
    for number, name in enumerate([part] if part else parts, start=1):
        new_acts, page = parts[name](terminal)
        acts += new_acts
        pages.append(f"{terminal.bold(f'{number}  {page.splitlines()[0]}')}\n" + _rest(page))
    succeeded = all(act.as_expected for act in acts)

    if as_json:
        body = {
            "schema_version": SCHEMA_VERSION,
            "hollowtrace_version": __version__,
            "demo_succeeded": succeeded,
            "runs": [
                {"name": a.name, "as_expected": a.as_expected, "report": a.report.to_dict()}
                for a in acts
            ],
        }
        print(json.dumps(body, indent=2), file=stream)
    else:
        intro = f"Synthetic data {terminal.sign('dot')} no network {terminal.sign('dot')} no model"
        print(f"\n{terminal.bold('Hollowtrace demo')}  {terminal.dim(intro)}\n", file=stream)
        print("\n\n".join(pages), file=stream)
        print(
            f"\n{_ending(succeeded, time.perf_counter() - started, command, terminal)}", file=stream
        )
    return EXIT_CLEAN if succeeded else EXIT_INCOMPLETE


def _rest(page: str) -> str:
    return "\n".join(page.splitlines()[1:])


def _context_part(terminal: Terminal) -> tuple[list[Act], str]:
    policy = ContextPolicy(keys={"orders": "order_id"})
    broken_recorder, fixed_recorder = ContextRecorder(), ContextRecorder()
    broken_request = orders.run_agent(broken_recorder, limited=True)
    fixed_request = orders.run_agent(fixed_recorder, limited=False)
    broken = broken_recorder.check(policy, target="demo: orders, limited")
    fixed = fixed_recorder.check(policy, target="demo: orders, complete")

    truth = orders.orders_needing_review(orders.build_request(orders.list_orders()))
    lost = {item.key["order_id"] for f in broken.findings for item in f.instances if item.key}
    blind = orders.orders_needing_review(broken_request)
    sees = orders.orders_needing_review(fixed_request)
    acts = [
        Act(
            "contextloss/broken",
            broken,
            [(f.code, f.count) for f in broken.findings] == [("missing-record", 60)]
            and not broken.errors
            and set(truth) <= lost
            and blind == [],
        ),
        Act("contextloss/fixed", fixed, fixed.ok and sees == truth),
    ]
    if not broken.findings:
        return acts, "ContextLoss did not see the expected loss"

    finding = broken.findings[0]
    bad, good = terminal.red(terminal.sign("bad")), terminal.green(terminal.sign("ok"))
    lines = [
        "ContextLoss: the answer was in the tool result, but not in the request",
        "   A query returns 100 orders. One needs review. Which one?",
        "",
        *_bars(broken_recorder, finding.where["transition"]["first_changed"], terminal),
        "",
        f"   {bad} {terminal.bold(finding.message)}",
        f"     {describe_instances(finding.instances, terminal, show_keys=True)}"
        f"{_including(truth, lost)}",
        f"     Answer from the request:     {terminal.red(_answer(blind))}",
        f"     Answer from the tool result: {terminal.green(_answer(truth))}",
        "",
        "   Fix: send the whole result",
    ]
    if fixed.ok:
        lines.append(
            f"   {good} {len(_orders(fixed_recorder, -1))} of {len(_orders(fixed_recorder, 0))} "
            f"orders arrive. Answer: {_answer(sees)}"
        )
    return acts, "\n".join(lines)


def _bars(recorder: ContextRecorder, first_changed: str, terminal: Terminal) -> list[str]:
    """Draw how many orders were still there after each recorded step."""
    total = len(_orders(recorder, 0))
    lines, previous, requests = [], total, 0
    for at, event in enumerate(recorder.events):
        count = len(_orders(recorder, at))
        requests += event.kind == "request"
        label = {"tool_result": event.tool, "stage": event.stage}.get(event.kind, "request")
        name = f"stage {event.stage}" if event.kind == "stage" else f"request {requests}"
        bar = terminal.sign("bar") * round(_BAR_WIDTH * count / total)
        line = f"     {label:<12} {bar:<{_BAR_WIDTH}} {count:>3} orders"
        if name == first_changed:
            line += terminal.red(f"  {terminal.sign('from')} {previous - count} lost here")
        lines.append(line)
        previous = count
    return lines


def _orders(recorder: ContextRecorder, at: int) -> list[Any]:
    value = recorder.events[at].value()
    if "messages" in value:
        value = json.loads(value["messages"][-1]["content"])
    return list(value["orders"])


def _including(wanted: list[int], lost: set[Any]) -> str:
    found = [str(order) for order in wanted if order in lost]
    return f", including {', '.join(found)}" if found else ""


def _answer(order_ids: list[int]) -> str:
    if not order_ids:
        return '"No orders need review."'
    return f'"Order {", ".join(map(str, order_ids))} needs review."'


def _memory_part(terminal: Terminal) -> tuple[list[Act], str]:
    broken = check_memory(LeakyStore, scenarios=["backup-restore"], target="demo: leaky store")
    fixed = check_memory(
        ForgettingStore, scenarios=["backup-restore"], target="demo: forgetting store"
    )
    [before], [after] = broken.details["scenarios"], fixed.details["scenarios"]
    restores = sum(step["event"].startswith("restore") for step in after["timeline"])
    acts = [
        Act(
            "ghostmemory/broken",
            broken,
            [(f.code, f.where["event"]) for f in broken.findings]
            == [("memory-revived", "restore the old backup")]
            and not broken.errors
            and before["retained"] is True,
        ),
        Act(
            "ghostmemory/fixed",
            fixed,
            fixed.ok and after["retained"] is True and restores == 2,
        ),
    ]
    if not broken.findings:
        return acts, "GhostMemory did not see the expected revival"

    finding = broken.findings[0]
    bad, good = terminal.red(terminal.sign("bad")), terminal.green(terminal.sign("ok"))
    lines = [
        "GhostMemory: the deletion worked, until someone restored a backup",
        "   A memory is deleted and verified gone. Then a backup from before that is restored.",
        "",
        *(f" {line}" for line in timeline(before, terminal)),
        "",
        f"   {bad} {terminal.bold(finding.message)}",
        "",
        "   Fix: keep a deletion record outside the backup, and apply it before any read",
    ]
    if fixed.ok:
        lines.append(
            f"   {good} Still gone after {restores} restores. The unrelated memory is still there"
        )
    return acts, "\n".join(lines)


def _ending(succeeded: bool, seconds: float, command: str, terminal: Terminal) -> str:
    if not succeeded:
        return terminal.yellow(
            "The demo did not observe what it should have. Please report this as a bug."
        )
    return "\n".join(
        [
            f"{terminal.green('Every failure was found and every fix holds.')} "
            f"{terminal.dim(f'{seconds:.1f}s')}",
            "",
            "Check your own code:",
            f"  {terminal.cyan(f'{command} contextloss --help')}   what did my agent drop?",
            f"  {terminal.cyan(f'{command} ghostmemory --help')}   do deleted memories come back?",
        ]
    )
