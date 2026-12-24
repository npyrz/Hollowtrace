"""Find the call behind each run of a tool that ``ContextRecorder.tool`` wraps.

A wrapped function does not know the ID of the call it answers. The model chose that ID, and
its call comes back in the next request with its name and arguments, streamed or not. That is
enough to tell which run belongs to which call. Where it is not, nothing is claimed.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from hollowtrace.contextloss.arguments import Received, compare_arguments, overlap
from hollowtrace.contextloss.diff import canonical
from hollowtrace.contextloss.requests import RequestView, SeenCall, ToolOutput


@dataclass(frozen=True, slots=True, eq=False)
class Run:
    """One execution. ``text`` identifies its result, and is None if it raised."""

    order: int
    tool: str
    arguments: Mapping[str, Any] | None = field(repr=False)
    result: Any = field(default=None, repr=False)
    text: str | None = field(default=None, repr=False)
    received: Received = field(default_factory=Received, repr=False)


@dataclass(slots=True)
class Matches:
    """Which run answers which call, and what stayed open."""

    calls: dict[str, Run] = field(default_factory=dict)
    unclear_calls: set[str] = field(default_factory=set)
    unmatched: list[Run] = field(default_factory=list)
    # The calls as the model made them, where that is known.
    asked: dict[str, SeenCall] = field(default_factory=dict)


Intact = Callable[[Any, ToolOutput], bool]


def match_runs(
    runs: Sequence[Run],
    requests: Iterable[tuple[int, RequestView]],
    replies: Iterable[tuple[int, Sequence[SeenCall]]],
    is_intact: Intact,
) -> Matches:
    """Go through the conversation in order and match each call when it is first answered."""
    found = Matches()
    open_runs = list(runs)
    replied = {call.call_id: call for _, calls in replies for call in calls}
    announced = dict(replied)
    seen: set[str] = set()
    for order, view in requests:
        announced |= {call.call_id: call for call in view.calls}
        outputs = {output.call_id: output for output in view.outputs}
        new = [i for i in (*(c.call_id for c in view.calls), *outputs) if i not in seen]
        new = list(dict.fromkeys(new))
        seen.update(new)
        ready = [run for run in open_runs if run.order < order]
        same_call: dict[tuple[str, str], list[SeenCall]] = defaultdict(list)
        for call_id in new:
            if (call := announced.get(call_id)) is not None:
                same_call[call.name, canonical(call.arguments)].append(call)
        # The most specific arguments choose first.
        for calls in sorted(same_call.values(), key=lambda c: -len(c[0].arguments or ())):
            fitting = [run for run in ready if _fits(run, calls[0])]
            taken = _pair([c.call_id for c in calls], fitting, outputs, is_intact, found)
            ready = [run for run in ready if run not in taken]
        names = Counter(call.name for call_id in new if (call := announced.get(call_id)))
        several = {name for name, count in names.items() if count > 1}
        open_calls = [
            announced[call_id]
            for call_id in new
            if call_id in announced
            and call_id not in found.calls
            and call_id not in found.unclear_calls
        ]
        for call, run in _pair_by_evidence(open_calls, ready, outputs, is_intact, several):
            found.calls[call.call_id] = run
            ready.remove(run)
        for call_id in new:  # calls that only the provider's side of the history has
            if call_id not in announced:
                same = [r for r in ready if _arrived(r, outputs.get(call_id), is_intact)]
                if same:
                    found.calls[call_id] = same[0]
                    ready.remove(same[0])
        open_runs = [run for run in open_runs if run.order >= order or run in ready]
    found.unmatched = open_runs
    # The application wrote the request, so a recorded reply is the better witness.
    found.asked = announced | replied
    return found


def _pair(
    call_ids: list[str],
    runs: list[Run],
    outputs: Mapping[str, ToolOutput],
    is_intact: Intact,
    found: Matches,
) -> list[Run]:
    """Match calls and runs that have the same name and arguments. Returns the runs used up."""
    waiting, left = [], list(runs)
    for call_id in call_ids:
        same = [run for run in left if _arrived(run, outputs.get(call_id), is_intact)]
        if same:
            found.calls[call_id] = same[0]
            left.remove(same[0])
        else:
            waiting.append(call_id)
    alike = len({run.text for run in left}) == 1
    if waiting and len(waiting) <= len(left) and (alike or len(left) == 1):
        for call_id in waiting:
            found.calls[call_id] = left.pop(0)
    elif left and waiting:
        found.unclear_calls.update(waiting)
        return [run for run in runs if run not in left]
    # A repeated run that gave the same result, or none, needs no call of its own.
    delivered = {found.calls[i].text for i in call_ids if i in found.calls}
    if delivered:
        delivered.add(None)
    return [run for run in runs if run not in left or run.text in delivered]


def _pair_by_evidence(
    calls: Sequence[SeenCall],
    runs: Sequence[Run],
    outputs: Mapping[str, ToolOutput],
    is_intact: Intact,
    several: set[str],
) -> list[tuple[SeenCall, Run]]:
    """Match what is left, although the run did not get the arguments that the call gave.

    That needs other evidence: the arguments mean the same, or the run's result came back under
    the ID of the call. If several would do, the one that shares most arguments is taken, and only
    if nothing else shares as many. Of ``several`` calls to a tool, one that shares no argument at
    all is never taken: another call may have the same result.
    """
    scores: dict[tuple[int, int], tuple[bool, int]] = {}
    known: dict[tuple[str | None, ToolOutput | None], bool] = {}  # many results are alike

    def arrived(run: Run, call: SeenCall) -> bool:
        output = outputs.get(call.call_id)
        alike = run.text, output and replace(output, call_id="")
        if alike not in known:
            known[alike] = _arrived(run, output, is_intact)
        return known[alike]

    for c, call in enumerate(calls):
        for r, run in enumerate(runs):
            if run.tool != call.name or call.arguments is None:
                continue
            equal = compare_arguments(call.arguments, run.received).ok
            shared = overlap(call.arguments, run.received)
            if equal or ((shared or call.name not in several) and arrived(run, call)):
                scores[c, r] = equal, shared
    pairs = []
    while scores:
        best = max(scores.values())
        top = [pair for pair, score in scores.items() if score == best]
        clear = [
            (c, r)
            for c, r in top
            if sum(c == other for other, _ in top) == sum(r == other for _, other in top) == 1
        ]
        pairs += [(calls[c], runs[r]) for c, r in clear]
        # What was tied stays open, and so does everything that could be meant instead.
        used_calls, used_runs = {c for c, _ in top}, {r for _, r in top}
        scores = {
            (c, r): score
            for (c, r), score in scores.items()
            if c not in used_calls and r not in used_runs
        }
    return pairs


def _arrived(run: Run, output: ToolOutput | None, is_intact: Intact) -> bool:
    return output is not None and run.text is not None and is_intact(run.result, output)


def _fits(run: Run, call: SeenCall) -> bool:
    """Same tool, and the same value for every argument that the model gave.

    A run may have more arguments, such as a database session that the application adds.
    """
    if run.tool != call.name:
        return False
    if run.arguments is None or call.arguments is None:
        return True
    return all(
        name in run.arguments and _alike(run.arguments[name], value)
        for name, value in call.arguments.items()
    )


def _alike(one: Any, other: Any) -> bool:
    """Equal, or equal once a framework turned ``"5"`` into ``5``."""
    if canonical(one) == canonical(other):
        return True
    simple = (str, int, float)
    return (
        isinstance(one, simple)
        and isinstance(other, simple)
        and str(one).casefold() == str(other).casefold()
    )
