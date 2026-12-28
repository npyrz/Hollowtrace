"""Turn recorded observations into findings.

For every tool result the check walks the later requests of the same trace, compares what
each one carried, and looks back through the recorded stages for the first one that changed.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from hollowtrace.contextloss import messages
from hollowtrace.contextloss.arguments import Received, compare_arguments
from hollowtrace.contextloss.decode import Decoded, decode, parse_container
from hollowtrace.contextloss.diff import Ambiguity, Comparison, Difference, canonical, compare
from hollowtrace.contextloss.elements import read_elements
from hollowtrace.contextloss.facts import Outcome, check_history
from hollowtrace.contextloss.paths import Item, Path, generalize, innermost_key, show
from hollowtrace.contextloss.policy import Allow, ContextPolicy
from hollowtrace.contextloss.requests import (
    RequestView,
    SeenCall,
    ToolOutput,
    read_reply,
    read_request,
)
from hollowtrace.contextloss.runs import Run, match_runs
from hollowtrace.contextloss.trace import Event
from hollowtrace.report import Finding, Instance, Note, Problem, Report, Suppressed

CHECK_NAME = "contextloss"


@dataclass(slots=True)
class _Request:
    trace_id: str
    index: int
    order: int
    view: RequestView | None
    body: Any = None  # only kept if there are facts to look for

    @property
    def label(self) -> str:
        return f"request {self.index}"


@dataclass(slots=True)
class _Call:
    trace_id: str
    call_id: str
    order: int
    tool: str
    raw: Any
    text: str

    @property
    def where(self) -> dict[str, Any]:
        return {"trace_id": self.trace_id, "call_id": self.call_id, "tool": self.tool}


@dataclass(slots=True)
class _Seen:
    """One observation of a call after its raw result: a stage or a request."""

    label: str
    differences: dict[tuple[str, Path], Difference]
    request: int | None = None
    is_stage: bool = False


@dataclass(slots=True)
class _Results:
    findings: list[Finding] = field(default_factory=list)
    errors: list[Problem] = field(default_factory=list)
    notes: list[Note] = field(default_factory=list)
    suppressed: list[Suppressed] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)
    compared: int = 0
    arguments: int = 0  # calls whose arguments were compared
    facts: list[tuple[str, Outcome]] = field(default_factory=list)  # with their trace
    rule_uses: dict[int, int] = field(default_factory=lambda: defaultdict(int))


def check_events(
    events: Iterable[Event], policy: ContextPolicy | None = None, *, target: str = "trace"
) -> Report:
    """Check recorded events against a policy."""
    policy = policy or ContextPolicy()
    out = _Results()
    traces: dict[str, list[tuple[int, Event]]] = defaultdict(list)
    for order, event in enumerate(events):
        traces[event.trace_id].append((order, event))
    for trace_id, observed in traces.items():
        try:
            _check_trace(trace_id, observed, policy, out)
        except RecursionError:
            out.errors.append(messages.nested_too_deeply({"trace_id": trace_id}))

    facts = _judge_facts(policy, out)
    if out.compared == 0 and not facts and not out.errors:
        out.errors.append(messages.nothing_compared())
    out.notes += [
        messages.unused_rule(rule.label())
        for number, rule in enumerate(policy.allow)
        if not out.rule_uses[number]
    ]
    return Report(
        check=CHECK_NAME,
        target=target,
        findings=tuple(out.findings),
        errors=tuple(out.errors),
        suppressed=tuple(out.suppressed),
        notes=tuple(out.notes),
        details={
            "calls": out.calls,
            "comparisons": out.compared,
            "arguments_compared": out.arguments,
            "facts_checked": facts,
        },
    )


def _check_trace(
    trace_id: str, observed: list[tuple[int, Event]], policy: ContextPolicy, out: _Results
) -> None:
    requests: list[_Request] = []
    results: dict[str, list[tuple[int, Event]]] = defaultdict(list)
    failed: dict[str, Event] = {}
    stages: dict[str, list[tuple[int, Event]]] = defaultdict(list)
    runs: list[tuple[int, Event]] = []
    replies: list[tuple[int, Sequence[SeenCall]]] = []
    for order, event in observed:
        if event.kind == "request":
            request = _open_request(event, order, len(requests) + 1, out)
            if policy.facts and request.view is not None:
                request.body = event.value()
            requests.append(request)
        elif event.kind == "tool_run":
            runs.append((order, event))
        elif event.kind == "reply":
            if event.payload is not None:
                replies.append((order, read_reply(event.value())))
        elif event.call_id is None:
            continue
        elif event.kind == "tool_result":
            results[event.call_id].append((order, event))
        elif event.kind == "stage":
            stages[event.call_id].append((order, event))
        else:
            failed[event.call_id] = event

    if policy.facts:
        bodies = [(r.index, r.body, r.view.history_on_server) for r in requests if r.view]
        wanted = {fact.name: fact.wanted for fact in policy.facts}
        outcomes, beside = check_history(bodies, wanted)
        out.facts += [(trace_id, outcome) for outcome in outcomes]
        out.notes += [messages.beside({"trace_id": trace_id, "request": n}) for n in beside]

    unclear = _name_runs(trace_id, runs, requests, replies, results, stages, failed, policy, out)
    calls: list[_Call] = []
    for call_id, recorded in results.items():
        order, event = recorded[0]
        where = {"trace_id": trace_id, "call_id": call_id, "tool": event.tool or "tool"}
        if len(recorded) > 1:
            out.errors.append(messages.repeated_call_id(where, len(recorded)))
            out.calls.append({**where, "status": "ambiguous"})
        elif event.payload is None:
            out.errors.append(messages.unavailable(where, "tool result", event.unavailable))
            out.calls.append({**where, "status": "unavailable"})
        else:
            raw = _structured(event.value())
            calls.append(_Call(trace_id, call_id, order, where["tool"], raw, canonical(raw)))

    names = [_Candidate(call_id, e.tool, order) for call_id, [(order, e), *_] in results.items()]
    names += [_Candidate(call_id, e.tool, 0) for call_id, e in failed.items()]
    _name_loose_outputs(requests, names, calls, policy, out)
    known = set(results) | set(failed) | unclear
    _report_uncaptured(trace_id, requests, known, policy, out)
    for call_id, event in failed.items():
        if call_id not in results:
            where = {"trace_id": trace_id, "call_id": call_id, "tool": event.tool or "tool"}
            out.calls.append({**where, "status": "failed"})
    for call in calls:
        if call.call_id in failed:
            out.errors.append(messages.call_failed(call.where))
            out.calls.append({**call.where, "status": "failed"})
        else:
            _check_call(call, stages[call.call_id], requests, calls, policy, out)


def _judge_facts(policy: ContextPolicy, out: _Results) -> int:
    """Report each fact over all conversations. Returns how many of them were really tested."""
    tested = 0
    lost: dict[tuple[str, int, tuple[int, ...]], list[str]] = defaultdict(list)
    for fact in policy.facts:
        found = [(trace_id, o) for trace_id, o in out.facts if o.fact == fact.name and o.seen]
        for trace_id, outcome in found:
            if outcome.lost:  # facts that went away together are one finding
                lost[trace_id, outcome.last_seen, outcome.lost].append(fact.name)
        unreadable = [(trace_id, o) for trace_id, o in found if o.unreadable and not o.lost]
        out.errors += [messages.unreadable_history(t, outcome) for t, outcome in unreadable]
        if any(outcome.tested for _, outcome in found):
            tested += 1
        elif not found:
            out.errors.append(messages.fact_not_observed(fact.name))
        elif not unreadable:
            out.errors.append(messages.shortening_not_observed(fact.name))
    out.findings += [messages.missing_facts(*place, names) for place, names in lost.items()]
    return tested


def _open_request(event: Event, order: int, index: int, out: _Results) -> _Request:
    where = {"trace_id": event.trace_id, "request": index}
    if event.payload is None:
        out.errors.append(messages.unavailable(where, "request", event.unavailable))
        return _Request(event.trace_id, index, order, None)
    view = read_request(event.value())
    if view is None:
        out.errors.append(messages.unrecognized_request(where))
    return _Request(event.trace_id, index, order, view)


@dataclass(frozen=True, slots=True)
class _Candidate:
    """A recorded call that an output without an ID may belong to."""

    call_id: str
    tool: str | None
    order: int


def _name_loose_outputs(
    requests: Sequence[_Request],
    recorded: Sequence[_Candidate],
    calls: Sequence[_Call],
    policy: ContextPolicy,
    out: _Results,
) -> None:
    """Find the recorded result behind each output that has a tool name but no call ID.

    What arrived intact is matched by its content. If one result and one output of a tool are
    left, they belong together. With more of them left, nothing is claimed.
    """
    results = {call.call_id: call for call in calls}
    for request in requests:
        view = request.view
        if view is None or not (view.loose_outputs or view.loose_calls):
            continue
        labelled = list(view.outputs)
        mentioned, unclear = set(view.call_ids), set(view.unread_ids)
        nameless = [entry for entry in view.loose_outputs if entry[0] is None]
        for tool in dict.fromkeys([t for t, _ in view.loose_outputs if t] + [*view.loose_calls]):
            sent = [output for name, output in view.loose_outputs if name == tool]
            missing = view.loose_calls.get(tool, 0) - len(sent)
            taken = {output.call_id for output in labelled}
            waiting = {
                c.call_id: results.get(c.call_id)
                for c in recorded
                if c.tool == tool and c.order < request.order and c.call_id not in taken
            }
            left = []
            for output in sent:
                same = next((i for i, c in waiting.items() if c and _is_intact(c, output)), None)
                if same is None:
                    left.append(output)
                else:
                    del waiting[same]
                    labelled.append(replace(output, call_id=same))
            only_failed = not any(waiting.values())
            if len(left) == len(waiting) == 1 or (only_failed and len(left) <= len(waiting)):
                pairs = list(zip(left, waiting, strict=False))
                labelled += [replace(output, call_id=call_id) for output, call_id in pairs]
                for _, call_id in pairs:
                    del waiting[call_id]
            elif left and (waiting or not policy.ignore_uncaptured):
                nameless += [(tool, output) for output in left]
                continue
            if missing >= len(waiting):
                mentioned |= waiting.keys()
            elif missing > 0:
                unclear |= waiting.keys()
        request.view = replace(
            view,
            outputs=tuple(labelled),
            call_ids=frozenset(mentioned),
            loose_outputs=tuple(nameless),
            unread_ids=frozenset(unclear),
        )
        if nameless:
            where = {"trace_id": request.trace_id, "request": request.index}
            out.errors.append(messages.unlabelled_outputs(where, len(nameless)))


def _is_intact(call: _Call, output: ToolOutput) -> bool:
    return _equals(call.raw, output)


def _equals(raw: Any, output: ToolOutput) -> bool:
    value, _ = _read_parts(raw, output.parts_for(raw))
    return canonical(value) == canonical(raw)


def _structured(raw: Any) -> Any:
    """A tool may return JSON as text. Its structure is what counts."""
    parsed = parse_container(raw) if isinstance(raw, str) else None
    return raw if parsed is None else parsed


def _name_runs(
    trace_id: str,
    recorded: Sequence[tuple[int, Event]],
    requests: Sequence[_Request],
    replies: Sequence[tuple[int, Sequence[SeenCall]]],
    results: dict[str, list[tuple[int, Event]]],
    stages: dict[str, list[tuple[int, Event]]],
    failed: dict[str, Event],
    policy: ContextPolicy,
    out: _Results,
) -> set[str]:
    """Turn the runs of wrapped tools into results of the calls they answer.

    Returns the calls that could belong to several runs.
    """
    if not recorded:
        return set()
    runs: list[Run] = []
    for order, event in recorded:
        tool = event.tool or "tool"
        if event.payload is None:
            where = {"trace_id": trace_id, "tool": tool}
            out.errors.append(messages.unavailable(where, "tool result", event.unavailable))
            continue
        value = event.value()
        raw = _structured(value.get("result"))
        text = None if value.get("failed") else canonical(raw)
        runs.append(Run(order, tool, value.get("arguments"), raw, text, _received(value)))
    views = [(r.order, r.view) for r in requests if r.view is not None]
    found = match_runs(runs, views, replies, _equals)

    # Without call IDs, a run gets one of its own and is matched by name later.
    without_ids = {name for _, view in views for name in view.loose_calls}
    without_ids |= {name for _, view in views for name, _ in view.loose_outputs if name}
    unmatched: dict[str, int] = defaultdict(int)
    for run in found.unmatched:
        if run.tool in without_ids:
            found.calls[f"{run.tool} run {runs.index(run) + 1}"] = run
        else:
            unmatched[run.tool] += 1
    for tool, count in unmatched.items():
        out.errors.append(messages.unmatched_run({"trace_id": trace_id, "tool": tool}, count))

    for call_id, run in found.calls.items():
        if (asked := found.asked.get(call_id)) is not None and asked.arguments:
            _check_arguments(trace_id, call_id, asked.arguments, run, policy, out)
        if run.text is None:
            failed.setdefault(call_id, Event("call_failed", trace_id, call_id, run.tool))
            continue
        payload = json.dumps(run.result)
        event = Event("tool_result", trace_id, call_id, run.tool, payload=payload)
        # Recorded by hand or by a callback as well: the earlier one is closer to the tool.
        both = sorted([*results.get(call_id, []), (run.order, event)], key=lambda e: e[0])
        if len(both) == 2:
            order, later = both.pop()
            name = "tool return" if later is event else "recorded result"
            stages[call_id].insert(0, (order, replace(later, kind="stage", stage=name)))
        results[call_id] = both
    return found.unclear_calls


def _received(run: dict[str, Any]) -> Received:
    unrecorded = run.get("unrecorded")  # older versions did not say, so nothing is certain
    return Received(
        run.get("arguments") or {},
        run.get("defaults") or {},
        None if unrecorded is None else frozenset(unrecorded),
    )


def _check_arguments(
    trace_id: str,
    call_id: str,
    asked: Mapping[str, Any],
    run: Run,
    policy: ContextPolicy,
    out: _Results,
) -> None:
    """ActionLoss: compare what the model asked for with what the tool was given."""
    out.arguments += 1
    where = {"trace_id": trace_id, "call_id": call_id, "tool": run.tool}
    step = {"last_intact": "model call", "first_changed": "tool run", "stages_observed": 0}
    check = compare_arguments(asked, run.received, policy.key_rules)
    groups: dict[tuple[Any, ...], list[Difference]] = defaultdict(list)
    for difference in (*check.differences, *check.unclear):
        rule = _allowing_rule(policy.allow, difference, run.tool, out)
        path = generalize(difference.path)
        if rule is None and difference in check.unclear:
            out.errors.append(messages.unclear_argument({**where, "path": path}))
            continue
        group = (rule, difference.code, path, difference.before, difference.after)
        groups[group].append(difference)
    for (rule, _, path, *_), members in groups.items():
        place = {**where, "path": path, "requests": [], "transition": step}
        found = messages.loss(members[0], len(members), place, _instances(members))
        if rule is None:
            out.findings.append(found)
        else:
            allowed = policy.allow[rule]
            out.suppressed.append(Suppressed(allowed.label(), allowed.reason, found))


def _report_uncaptured(
    trace_id: str,
    requests: Sequence[_Request],
    known: set[str],
    policy: ContextPolicy,
    out: _Results,
) -> None:
    first_seen: dict[str, int] = {}
    for request in requests:
        for output in request.view.outputs if request.view else ():
            if output.call_id not in known:
                first_seen.setdefault(output.call_id, request.index)
    for call_id, index in first_seen.items():
        where = {"trace_id": trace_id, "call_id": call_id, "request": index}
        if policy.ignore_uncaptured:
            out.notes.append(messages.uncaptured_note(where))
        else:
            out.errors.append(messages.uncaptured(where))


def _check_call(
    call: _Call,
    stages: Sequence[tuple[int, Event]],
    requests: Sequence[_Request],
    siblings: Sequence[_Call],
    policy: ContextPolicy,
    out: _Results,
) -> None:
    later = [request for request in requests if request.order > call.order]
    if not later:
        out.errors.append(messages.not_delivered(call.where))
        out.calls.append({**call.where, "status": "not-delivered"})
        return
    if policy.history != "all":
        # An application may ask for a title or a moderation verdict before it answers. Such a
        # request says nothing about this call, but only if a later one does.
        start = next((n for n, r in enumerate(later) if _concerns(call, r.view)), 0)
        for request in later[:start]:
            out.notes.append(messages.side_request({**call.where, "request": request.index}))
        later = later[start:]
    if policy.history == "first":
        later = later[:1]

    seen: list[tuple[int, _Seen]] = []
    skipped_stages: list[str] = []
    for order, event in stages:
        if order < call.order:
            continue
        label = f"stage {event.stage}"
        if event.payload is None:
            skipped_stages.append(label)
            continue
        value = event.value()
        parts = (value,) if isinstance(value, str) else None
        differences, _, _ = _differences(call, value, parts, policy, siblings)
        seen.append((order, _Seen(label, {d.identity: d for d in differences}, is_stage=True)))

    errors_before = len(out.errors)
    compared: list[int] = []
    # A conversation sends the same text again with every request. Compare it once.
    known: dict[tuple[str, ...], tuple[list[Difference], Comparison, Decoded | None]] = {}
    delivered = False  # or possibly delivered, in a request that cannot be read
    unread = False
    for request in later:
        if request.view is None:
            delivered = True
            continue
        outputs = [o for o in request.view.outputs if o.call_id == call.call_id]
        if len(outputs) > 1:
            out.errors.append(
                messages.repeated_output({**call.where, "request": request.index}, len(outputs))
            )
            delivered = True
            continue
        if not outputs and call.call_id in request.view.unread_ids:
            if not unread:
                out.errors.append(messages.unread_call({**call.where, "request": request.index}))
            delivered = unread = True
            continue
        if not outputs and request.view.loose_outputs:
            delivered = True  # one of them may be this result, and the error is already reported
            continue
        if outputs:
            sent = outputs[0].parts_for(call.raw)
            if sent not in known:
                known[sent] = _differences(call, None, sent, policy, siblings)
            differences, comparison, form = known[sent]
            delivered = True
            _explain(call, request, outputs[0], comparison, form, out)
        elif _may_be_absent(call, request.view, delivered, policy):
            if not request.view.history_on_server:
                out.notes.append(messages.trimmed({**call.where, "request": request.index}))
            continue
        else:
            differences = [Difference("missing-result", ())]
        compared.append(request.index)
        out.compared += 1
        seen.append(
            (
                request.order,
                _Seen(request.label, {d.identity: d for d in differences}, request.index),
            )
        )

    seen.sort(key=lambda entry: entry[0])
    chain = [entry for _, entry in seen]
    violations = _summarize(call, chain, skipped_stages, policy, out)
    if len(out.errors) > errors_before:
        status = "incomplete"
    elif violations:
        status = "changed"
    else:
        status = "intact" if compared else "not-compared"
    out.calls.append({**call.where, "status": status, "requests": compared})


def _concerns(call: _Call, view: RequestView | None) -> bool:
    """Whether a request mentions this call, or cannot be read well enough to rule it out."""
    return (
        view is None
        or bool(view.loose_outputs)
        or call.call_id in view.call_ids
        or call.call_id in view.unread_ids
        or any(output.call_id == call.call_id for output in view.outputs)
    )


def _may_be_absent(call: _Call, view: RequestView, delivered: bool, policy: ContextPolicy) -> bool:
    """Whether a request may leave this result out. A first delivery is always required."""
    if not delivered:
        return False
    if view.history_on_server:
        return True
    return policy.history == "paired" and call.call_id not in view.call_ids


def _differences(
    call: _Call,
    value: Any,
    parts: tuple[str, ...] | None,
    policy: ContextPolicy,
    siblings: Sequence[_Call],
) -> tuple[list[Difference], Comparison, Decoded | None]:
    """Compare a raw result with a value (from a stage) or with text parts (from a request)."""
    decoded: Decoded | None = None
    if parts is not None:
        value, decoded = _read_parts(call.raw, parts)
    if decoded is not None and decoded.form == "text":
        return [_text_difference(call.raw, decoded.value)], Comparison(), decoded
    comparison = compare(call.raw, value, policy.key_rules)
    differences = list(comparison.differences)
    if decoded is not None and decoded.form == "broken-json":
        # Whatever did not survive the cut is reported next to the cut itself.
        cut = f"stops being readable at character {decoded.stopped_at} of {decoded.length}"
        differences.insert(0, Difference("broken-json", (), after=cut))
        if type(value) is not type(call.raw):
            differences = differences[:1]
    elif differences and (other := _swapped_with(call, value, siblings)):
        return [Difference("wrong-result", (), after=other)], Comparison(), decoded
    return differences, comparison, decoded


def _read_parts(raw: Any, parts: tuple[str, ...]) -> tuple[Any, Decoded | None]:
    """Recover the value behind the text of a tool message, guided by the raw result."""
    text = parts[0] if len(parts) == 1 else "\n".join(parts)
    if isinstance(raw, dict | list):
        decoded = decode(text)
        if isinstance(raw, list) and raw:
            whole = isinstance(decoded.value, list)
            if whole and decoded.form == "json" and len(parts) == 1 and len(raw) > 1:
                return decoded.value, decoded
            sent = read_elements(raw, parts)
            if sent is not None and (
                not whole or len(parts) > 1 or canonical(sent) == canonical(raw)
            ):
                return sent, None
        return decoded.value, decoded
    if isinstance(raw, str) and text == raw:
        return text, None
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        value = text
    if canonical(value) == canonical(raw):
        return value, None
    if isinstance(raw, str):
        return text, Decoded("text", text, len(text))
    return value, None


def _text_difference(raw: Any, sent: str) -> Difference:
    if not isinstance(raw, str):
        return Difference("replaced-by-text", ())
    if len(sent) < len(raw) and _common_prefix(raw, sent) >= max(1, len(sent) // 2):
        return Difference(
            "cut-off-text", (), before=f"{len(raw)} characters", after=f"{len(sent)} characters"
        )
    return Difference("changed-value", (), "string", "empty string" if not sent else "string")


def _common_prefix(one: str, two: str) -> int:
    length = 0
    for a, b in zip(one, two, strict=False):
        if a != b:
            break
        length += 1
    return length


def _swapped_with(call: _Call, value: Any, siblings: Sequence[_Call]) -> str | None:
    text = canonical(value)
    return next((s.call_id for s in siblings if s.call_id != call.call_id and s.text == text), None)


def _explain(
    call: _Call,
    request: _Request,
    output: ToolOutput,
    comparison: Comparison,
    decoded: Decoded | None,
    out: _Results,
) -> None:
    """Record what is unclear or merely worth knowing about one comparison."""
    where = {**call.where, "request": request.index}
    for ambiguity in comparison.ambiguities:
        out.errors.append(_ambiguous(where, ambiguity))
    for path in sorted(comparison.reordered):
        out.notes.append(messages.reordered({**where, "path": path}))
    for path in sorted(comparison.duplicate_keys):
        out.notes.append(messages.duplicate_keys({**where, "path": path}))
    for path in sorted(comparison.paired_by_position):
        out.notes.append(messages.paired_by_position({**where, "path": path}))
    if decoded is not None and decoded.form == "wrapped-json":
        out.notes.append(messages.wrapped(where))
    if decoded is not None and decoded.form == "python-repr":
        out.notes.append(messages.python_repr(where))
    if output.has_other_media:
        out.notes.append(messages.other_media(where))


def _ambiguous(where: dict[str, Any], ambiguity: Ambiguity) -> Problem:
    return messages.ambiguous_records(
        {**where, "path": generalize((*ambiguity.path, Item(0)))},
        ambiguity.unpaired_before,
        ambiguity.unpaired_after,
        ambiguity.key,
    )


def _summarize(
    call: _Call,
    chain: Sequence[_Seen],
    skipped_stages: Sequence[str],
    policy: ContextPolicy,
    out: _Results,
) -> int:
    """Group differences into findings. Each loss is reported once, where it first appeared."""
    first: dict[tuple[str, Path], tuple[int, Difference]] = {}
    carried: dict[tuple[str, Path], list[int]] = defaultdict(list)
    for position, entry in enumerate(chain):
        if entry.request is None:
            continue
        for identity, difference in entry.differences.items():
            first.setdefault(identity, (position, difference))
            carried[identity].append(entry.request)

    groups: dict[tuple[Any, ...], list[Difference]] = defaultdict(list)
    transitions: dict[tuple[Any, ...], dict[str, Any]] = {}
    allowed: dict[tuple[Any, ...], tuple[Allow, list[Difference]]] = {}
    for identity, (position, difference) in first.items():
        transition = _transition(chain, position, difference)
        group = (
            difference.code,
            generalize(difference.path),
            difference.before if difference.code.startswith("changed") else None,
            difference.after if difference.code.startswith("changed") else None,
            tuple(carried[identity]),
            transition["last_intact"],
            transition["first_changed"],
        )
        transitions[group] = transition
        number = _allowing_rule(policy.allow, difference, call.tool, out)
        if number is None:
            groups[group].append(difference)
        else:
            allowed.setdefault((number, *group), (policy.allow[number], []))[1].append(difference)

    def finding(group: tuple[Any, ...], members: list[Difference]) -> Finding:
        where = {
            **call.where,
            "path": group[1],
            "requests": list(group[4]),
            "transition": transitions[group],
        }
        if skipped_stages:
            where["unreadable_stages"] = list(skipped_stages)
        return messages.loss(members[0], len(members), where, _instances(members))

    found = [finding(group, members) for group, members in groups.items()]
    out.findings += found
    for key, (rule, members) in allowed.items():
        out.suppressed.append(Suppressed(rule.label(), rule.reason, finding(key[1:], members)))
    return len(found)


def _allowing_rule(
    rules: Sequence[Allow], difference: Difference, tool: str, out: _Results
) -> int | None:
    for number, rule in enumerate(rules):
        if rule.covers(difference, tool) and (
            rule.limit is None or out.rule_uses[number] < rule.limit
        ):
            out.rule_uses[number] += 1
            return number
    return None


def _transition(chain: Sequence[_Seen], position: int, difference: Difference) -> dict[str, Any]:
    """Find the step after which the difference was present all the way to this request."""
    changed = position
    while changed > 0 and _shows(chain[changed - 1], difference):
        changed -= 1
    return {
        "last_intact": chain[changed - 1].label if changed else "tool result",
        "first_changed": chain[changed].label,
        "stages_observed": sum(entry.is_stage for entry in chain[:position]),
    }


def _shows(entry: _Seen, difference: Difference) -> bool:
    """Whether an earlier observation already had this difference, or a larger one around it."""
    if difference.identity in entry.differences:
        return True
    path = difference.path
    return any(
        path[: len(other)] == other
        for code, other in entry.differences
        if len(other) < len(path) and code != "broken-json"
    )


def _instances(members: Sequence[Difference]) -> tuple[Instance, ...]:
    return tuple(
        Instance(show(m.path), innermost_key(m.path), revealed_path=show(m.path, reveal=True))
        for m in members
        if m.path
    )
