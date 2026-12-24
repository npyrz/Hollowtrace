"""Every sentence ContextLoss can say, in one place.

Messages name fields, counts and positions. They never quote a value from your data.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from hollowtrace.contextloss.arguments import CHANGED, DEFAULT, MISSING
from hollowtrace.contextloss.diff import Difference
from hollowtrace.contextloss.facts import Outcome
from hollowtrace.report import Finding, Instance, Note, Problem, plural


@dataclass(frozen=True, slots=True)
class _Loss:
    """One group of equal differences, with the phrases most messages need."""

    sample: Difference
    count: int
    where: Mapping[str, Any]

    @property
    def spread(self) -> str:
        return f" in {self.count} places" if self.count > 1 else ""

    @property
    def place(self) -> str:
        """Where to look, without guessing when only the endpoints were observed."""
        step = self.where["transition"]
        if step["stages_observed"] == 0 and step["last_intact"] == "tool result":
            return "between the tool result and the request"
        if step["last_intact"].startswith("request"):
            return f"where history is rebuilt after {step['last_intact']}"
        return f"in the step that produces {step['first_changed']}"


def loss(
    sample: Difference, count: int, where: Mapping[str, Any], instances: tuple[Instance, ...]
) -> Finding:
    """Build the finding for a group of equal differences."""
    message, fix = _DESCRIPTIONS[sample.code](_Loss(sample, count, where))
    return Finding(sample.code, message, fix, count, where, instances)


def _missing_record(it: _Loss) -> tuple[str, str]:
    return (
        f"{it.count} of {plural(it.sample.total or it.count, 'record')} never reached the "
        "model request",
        f"Look {it.place} for a limit, slice or token budget. Send every record, or compute "
        "the answer from the full result and send that instead.",
    )


def _missing_field(it: _Loss) -> tuple[str, str]:
    return (
        f"A field the tool returned is missing from the request{it.spread}",
        f"Look {it.place} for a field list or schema that leaves it out. If that is intended, "
        "add an allow rule for this path.",
    )


def _missing_result(it: _Loss) -> tuple[str, str]:
    return (
        "The whole tool result is missing from the request",
        f"Look {it.place} for the message list being filtered or trimmed. Keep a tool result "
        "for as long as its call is in the history.",
    )


def _changed_value(it: _Loss) -> tuple[str, str]:
    after = it.sample.after or ""
    became = f" (now an {after})" if after.startswith("empty") else ""
    return (
        f"A value differs from what the tool returned{it.spread}{became}",
        f"Look {it.place} for rounding, formatting or redaction. For an intended redaction, "
        "allow this path with its exact replacement.",
    )


def _changed_type(it: _Loss) -> tuple[str, str]:
    return (
        f"A value changed type from {it.sample.before} to {it.sample.after}{it.spread}",
        f"Look {it.place} for a conversion such as str(), a default value or a serializer "
        "that rewrites types.",
    )


def _unexpected_record(it: _Loss) -> tuple[str, str]:
    return (
        f"The request carries {plural(it.count, 'record')} the tool never returned",
        f"Look {it.place} for merged, cached or duplicated results.",
    )


def _unexpected_field(it: _Loss) -> tuple[str, str]:
    return (
        f"The request carries a field the tool never returned{it.spread}",
        f"Look {it.place} for a wrapper or enrichment step. If it is intended, add an allow "
        "rule for this path.",
    )


def _broken_json(it: _Loss) -> tuple[str, str]:
    return (
        f"The tool output in the request is broken JSON. It {it.sample.after}",
        f"Look {it.place} for text being cut by length. Shorten the data before serializing "
        "it, never the JSON string itself.",
    )


def _replaced_by_text(_: _Loss) -> tuple[str, str]:
    return (
        "The structured result was replaced by text",
        "Hollowtrace compares structure and does not judge summaries. Send the structured "
        "result, or record the text itself as the tool result if that is the contract.",
    )


def _cut_off_text(it: _Loss) -> tuple[str, str]:
    return (
        f"The text result was cut from {it.sample.before} to {it.sample.after}",
        f"Look {it.place} for a length limit. If you must shorten text, say so in the message "
        "so the model knows.",
    )


def _wrong_result(it: _Loss) -> tuple[str, str]:
    return (
        f"The request sends the result of {it.sample.after} under this call",
        "Pair results with calls by tool-call ID, not by list position or completion order.",
    )


def _argument(it: _Loss) -> str:
    return str(it.where["path"]).removeprefix("$.")


def _missing_argument(it: _Loss) -> tuple[str, str]:
    if it.sample.total is not None:
        what = f"{it.count} of {plural(it.sample.total, 'item')} in {_argument(it)}"
        return (
            f"{what} never reached the tool",
            "Look between the model's call and the tool for a limit, slice or filter. The tool "
            "did less than the model asked for.",
        )
    default = ", so it used its default" if it.sample.after == DEFAULT else ""
    return (
        f"The argument {_argument(it)} never reached the tool{it.spread}{default}",
        "Look between the model's call and the tool for a schema, signature or wrapper that "
        "leaves it out. Pass it on, or return an error so that the model knows.",
    )


def _changed_argument(it: _Loss) -> tuple[str, str]:
    before, after = it.sample.before or "", it.sample.after or ""
    became = "" if after == before else f" (from {before} to {after})"
    return (
        f"The argument {_argument(it)} reached the tool with another value{it.spread}{became}",
        "Look between the model's call and the tool for a limit, default or conversion. If it is "
        "intended, tell the model in the result, and allow this path with its exact replacement.",
    )


_DESCRIPTIONS: dict[str, Callable[[_Loss], tuple[str, str]]] = {
    "missing-record": _missing_record,
    "missing-field": _missing_field,
    "missing-result": _missing_result,
    "changed-value": _changed_value,
    "changed-type": _changed_type,
    "unexpected-record": _unexpected_record,
    "unexpected-field": _unexpected_field,
    "broken-json": _broken_json,
    "replaced-by-text": _replaced_by_text,
    "cut-off-text": _cut_off_text,
    "wrong-result": _wrong_result,
    MISSING: _missing_argument,
    CHANGED: _changed_argument,
}
FINDING_CODES = tuple(_DESCRIPTIONS)


# The name of a fact is in ``where`` and not in the message, because the summary for GitHub quotes
# nothing from a policy.
def missing_facts(
    trace_id: str, last_seen: int, lost: Sequence[int], names: Sequence[str]
) -> Finding:
    step = {
        "last_intact": f"request {last_seen}",
        "first_changed": f"request {lost[0]}",
        "stages_observed": 0,
    }
    where = {
        "trace_id": trace_id,
        "facts": list(names),
        "requests": list(lost),
        "transition": step,
    }
    return Finding(
        "missing-fact",
        "A fact that must stay is no longer in the request"
        if len(names) == 1
        else f"{len(names)} facts that must stay are no longer in the request",
        "Look at how the history is summarized or cut. Tell the summary to keep them, or send them "
        "outside of the history, for example in the system prompt. If the summary uses other "
        "words, add those to the fact. If this is a new conversation, use a new trace ID.",
        count=len(names),
        where=where,
    )


def fact_not_observed(fact: str) -> Problem:
    return Problem(
        "fact-not-observed",
        "No request has this fact, so nothing can be said about it",
        "Check its text. It has to appear as you wrote it, apart from upper and lower case.",
        {"fact": fact},
    )


def shortening_not_observed(fact: str) -> Problem:
    return Problem(
        "shortening-not-observed",
        "The message with this fact was never dropped from the history, so nothing was tested",
        "Make the conversation long enough, or the limit low enough, that your application cuts "
        "the history, and record the request after that. A request only counts for the same "
        "conversation if it has the same tools or system prompt.",
        {"fact": fact},
    )


def unreadable_history(trace_id: str, outcome: Outcome) -> Problem:
    return Problem(
        "unreadable-history",
        "The provider shortened the history on its side, so nobody can see if this fact is left",
        "Test this with a summary that your application writes, or send the fact outside of the "
        "history, for example in the system prompt.",
        {"trace_id": trace_id, "fact": outcome.fact, "request": outcome.unreadable},
    )


def beside(where: Mapping[str, Any]) -> Note:
    return Note(
        "side-request",
        "This request does not continue the conversation, so it was not searched for facts",
        where,
    )


def nothing_compared() -> Problem:
    return Problem(
        "nothing-compared",
        "No tool result was compared with a request",
        "Record at least one tool result and the model request that follows it.",
    )


def unmatched_run(where: Mapping[str, Any], count: int) -> Problem:
    return Problem(
        "unmatched-run",
        f"{plural(count, 'run')} of this tool cannot be matched with a call in the requests",
        "Capture the request that follows, under the same trace ID. If the model knows the tool "
        "by another name, use recorder.tool(name=...). If the provider keeps the history, pass "
        "each reply to recorder.reply. If the arguments and the result both changed on the way, "
        "use recorder.tool_result with the call ID.",
        where,
    )


def unclear_argument(where: Mapping[str, Any]) -> Problem:
    name = str(where["path"]).removeprefix("$.")
    return Problem(
        "unclear-argument",
        f"The argument {name} did not reach the tool under this name, but may have under another",
        "Wrap the function that takes the arguments under the names that the model uses. For "
        "custom types, pass to_json= to ContextRecorder.",
        where,
    )


def not_delivered(where: Mapping[str, Any]) -> Problem:
    return Problem(
        "not-delivered",
        "No model request was captured after this tool result",
        "Attach the recorder to the client that sends the next request, and use the same "
        "trace ID for both. The hook skips formats it does not know. For those, call "
        "recorder.request yourself.",
        where,
    )


def call_failed(where: Mapping[str, Any]) -> Problem:
    return Problem(
        "call-failed",
        "The tool returned a result, but the call ended in an error before any delivery",
        "Fix the error between the tool and your application, then run the check again.",
        where,
    )


def unavailable(where: Mapping[str, Any], what: str, reason: str | None) -> Problem:
    detail = f": {reason}" if reason else ""
    return Problem(
        "capture-unavailable",
        f"The {what} could not be captured{detail}",
        "Record the complete value. For custom types, pass to_json= to ContextRecorder.",
        where,
    )


def nested_too_deeply(where: Mapping[str, Any]) -> Problem:
    return Problem(
        "capture-unavailable",
        "A tool result or request is nested too deeply to compare",
        "Record a flatter value, for example only the part that the model needs.",
        where,
    )


def unrecognized_request(where: Mapping[str, Any]) -> Problem:
    return Problem(
        "unrecognized-request",
        "The request body is not a format Hollowtrace can read",
        'Record {"tool_outputs": [{"call_id": ..., "content": ...}]} for other providers.',
        where,
    )


def unread_call(where: Mapping[str, Any]) -> Problem:
    return Problem(
        "unrecognized-request",
        "The request mentions this tool call in a form Hollowtrace cannot read",
        'Record {"tool_outputs": [{"call_id": ..., "content": ...}]} for other providers.',
        where,
    )


def unlabelled_outputs(where: Mapping[str, Any], count: int) -> Problem:
    return Problem(
        "unlabelled-output",
        f"The request has {plural(count, 'tool output')} without a tool-call ID",
        "Send the tool-call ID with every tool output so results can be told apart. Where the API "
        "has no IDs, record each result with the name of its tool.",
        where,
    )


def uncaptured(where: Mapping[str, Any]) -> Problem:
    return Problem(
        "uncaptured-result",
        "The request has a tool output whose raw result was never recorded",
        "Record every tool result, or pass --ignore-uncaptured to check only recorded ones.",
        where,
    )


def repeated_call_id(where: Mapping[str, Any], count: int) -> Problem:
    return Problem(
        "ambiguous-call",
        f"{count} tool results were recorded under the same trace and call ID",
        "Use one trace ID per conversation, or make call IDs unique within a trace.",
        where,
    )


def repeated_output(where: Mapping[str, Any], count: int) -> Problem:
    return Problem(
        "ambiguous-call",
        f"The request has {count} tool outputs with the same call ID",
        "Send exactly one tool output per call.",
        where,
    )


def ambiguous_records(
    where: Mapping[str, Any], before: int, after: int, key: Sequence[str] | None
) -> Problem:
    path = str(where["path"]).removeprefix("$.").removesuffix("[*]") or "$"
    fix = (
        f"Records share the same {' + '.join(key)}, or lost it on the way. Choose a key that "
        "is unique and survives."
        if key
        else f"Name a stable key, for example --key {path}=id."
    )
    return Problem(
        "ambiguous-records",
        f"{plural(before, 'record')} from the tool and {after} in the request differ and "
        "cannot be paired",
        fix,
        where,
    )


def uncaptured_note(where: Mapping[str, Any]) -> Note:
    return Note("uncaptured-result", "Skipped a tool output with no recorded result", where)


def trimmed(where: Mapping[str, Any]) -> Note:
    return Note(
        "history-trimmed",
        "A later request dropped this call together with its result. Use --history all to "
        "treat that as a loss",
        where,
    )


def side_request(where: Mapping[str, Any]) -> Note:
    return Note(
        "side-request",
        "This request does not mention the call, but a later one does, so it was skipped as "
        "unrelated. Use --history all to treat that as a loss",
        where,
    )


def reordered(where: Mapping[str, Any]) -> Note:
    return Note("reordered", "Records arrived in a different order, with nothing lost by it", where)


def duplicate_keys(where: Mapping[str, Any]) -> Note:
    return Note("duplicate-keys", "Some records share the same key and were paired by value", where)


def paired_by_position(where: Mapping[str, Any]) -> Note:
    return Note(
        "paired-by-position",
        "Records have no usable key, so changed ones were paired by position",
        where,
    )


def wrapped(where: Mapping[str, Any]) -> Note:
    return Note("wrapped-json", "The JSON result is embedded in other text", where)


def python_repr(where: Mapping[str, Any]) -> Note:
    return Note(
        "python-repr", "The result was sent as a Python repr instead of JSON. Use json.dumps", where
    )


def other_media(where: Mapping[str, Any]) -> Note:
    return Note("other-media", "Non-text parts of the tool output were not compared", where)


def unused_rule(rule: str) -> Note:
    return Note("unused-rule", f"The rule {rule} matched nothing", {"rule": rule})
