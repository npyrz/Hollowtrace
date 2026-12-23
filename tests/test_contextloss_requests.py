"""Matching results to requests across providers, turns, threads and stages."""

from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from typing import Any

import pytest

from hollowtrace import ContextPolicy, ContextRecorder, Report
from tests.helpers import chat, codes

ROWS = {"rows": [{"id": n, "status": "open"} for n in range(4)]}
SHORT = {"rows": ROWS["rows"][:3]}


def anthropic(call_id: str, content: Any) -> dict[str, Any]:
    use = {"type": "tool_use", "id": call_id, "name": "t", "input": {}}
    result = {"type": "tool_result", "tool_use_id": call_id, "content": content}
    return {
        "model": "example",
        "max_tokens": 10,
        "messages": [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": [use]},
            {"role": "user", "content": [result]},
        ],
    }


def responses(call_id: str, output: Any, **extra: Any) -> dict[str, Any]:
    items = [
        {"type": "function_call", "call_id": call_id, "name": "t", "arguments": "{}"},
        {"type": "function_call_output", "call_id": call_id, "output": output},
    ]
    return {"model": "example", "input": items, **extra}


@pytest.mark.parametrize(
    "build",
    [
        lambda text: chat(("c1", text)),
        lambda text: {
            "messages": [
                {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": text}]}
            ]
        },
        lambda text: responses("c1", text),
        lambda text: responses("c1", [{"type": "input_text", "text": text}]),
        lambda text: anthropic("c1", text),
        lambda text: anthropic("c1", [{"type": "text", "text": text}]),
        lambda text: {"tool_outputs": [{"call_id": "c1", "content": text}]},
    ],
    ids=[
        "chat",
        "chat-parts",
        "responses",
        "responses-parts",
        "anthropic",
        "anthropic-parts",
        "generic",
    ],
)
def test_every_wire_format(build: Any) -> None:
    for sent, exit_code in ((ROWS, 0), (SHORT, 1)):
        recorder = ContextRecorder()
        recorder.tool_result("c1", ROWS, tool="t")
        recorder.request(build(json.dumps(sent)))
        assert recorder.check().exit_code == exit_code


def test_one_text_block_per_list_element_is_reassembled() -> None:
    recorder = ContextRecorder()
    recorder.tool_result("c1", ROWS["rows"], tool="t")
    blocks = [{"type": "text", "text": json.dumps(row)} for row in ROWS["rows"]]
    recorder.request(anthropic("c1", blocks))
    assert recorder.check().ok


def test_a_missing_tool_message_is_a_loss() -> None:
    recorder = ContextRecorder()
    recorder.tool_result("c1", ROWS, tool="t")
    recorder.request(chat(calls=["c1"]))
    report = recorder.check()
    assert report.exit_code == 1
    assert codes(report) == [("missing-result", "$", 1)]


def test_an_emptied_message_list_is_a_loss_too() -> None:
    recorder = ContextRecorder()
    recorder.tool_result("c1", ROWS, tool="t")
    recorder.request({"messages": []})
    assert codes(recorder.check()) == [("missing-result", "$", 1)]


class TestTurns:
    def record(self, *requests: dict[str, Any]) -> ContextRecorder:
        recorder = ContextRecorder()
        recorder.tool_result("c1", ROWS, tool="first")
        recorder.request(chat(("c1", json.dumps(ROWS))))
        recorder.tool_result("c2", {"b": 1}, tool="second")
        for request in requests:
            recorder.request(request)
        return recorder

    def test_the_turn_where_history_loses_a_result_is_named(self) -> None:
        later = chat(("c2", '{"b": 1}'), calls=["c1", "c2"])
        report = self.record(later).check()
        [finding] = report.findings
        assert (finding.code, finding.where["tool"]) == ("missing-result", "first")
        assert finding.where["requests"] == [2]
        assert finding.where["transition"]["last_intact"] == "request 1"
        assert finding.where["transition"]["first_changed"] == "request 2"

    def test_a_loss_that_persists_is_reported_once(self) -> None:
        cut = chat(("c1", json.dumps(SHORT)), ("c2", '{"b": 1}'))
        report = self.record(cut, cut, cut).check()
        [finding] = report.findings
        assert finding.where["requests"] == [2, 3, 4]

    def test_dropping_an_old_call_with_its_result_depends_on_the_policy(self) -> None:
        recorder = self.record(chat(("c2", '{"b": 1}')))
        default = recorder.check()
        assert (default.status, [n.code for n in default.notes]) == ("clean", ["history-trimmed"])
        assert codes(recorder.check(ContextPolicy(history="all"))) == [("missing-result", "$", 1)]

    def test_first_only_ignores_later_compaction(self) -> None:
        cleared = chat(("c1", "[cleared]"), ("c2", '{"b": 1}'))
        recorder = self.record(cleared)
        assert recorder.check().exit_code == 1
        assert recorder.check(ContextPolicy(history="first")).ok

    def test_history_kept_by_the_provider_is_not_a_loss(self) -> None:
        recorder = ContextRecorder()
        recorder.tool_result("c1", ROWS, tool="t")
        recorder.request(responses("c1", json.dumps(ROWS)))
        recorder.request({"input": [], "previous_response_id": "resp_1"})
        report = recorder.check()
        assert (report.status, report.notes) == ("clean", ())

    def test_a_result_the_provider_never_saw_is_still_a_loss(self) -> None:
        recorder = ContextRecorder()
        recorder.tool_result("c1", ROWS, tool="t")
        recorder.request({"input": [], "previous_response_id": "resp_1"})
        assert codes(recorder.check()) == [("missing-result", "$", 1)]


class TestStages:
    def check(self, *stages: tuple[str, Any], sent: Any = SHORT) -> Report:
        recorder = ContextRecorder()
        recorder.tool_result("c1", ROWS, tool="t")
        for name, value in stages:
            recorder.stage(name, "c1", value)
        recorder.request(chat(("c1", sent if isinstance(sent, str) else json.dumps(sent))))
        return recorder.check()

    def transition(self, report: Report) -> tuple[str, str]:
        step = report.findings[0].where["transition"]
        return step["last_intact"], step["first_changed"]

    def test_the_first_changed_stage_is_named(self) -> None:
        report = self.check(("cache", ROWS), ("limit", SHORT), ("render", json.dumps(SHORT)))
        assert self.transition(report) == ("stage cache", "stage limit")

    def test_a_loss_after_every_stage_points_at_the_request(self) -> None:
        report = self.check(("cache", ROWS), ("render", json.dumps(ROWS)))
        assert self.transition(report) == ("stage render", "request 1")

    def test_a_loss_repaired_before_the_request_is_not_a_finding(self) -> None:
        assert self.check(("limit", SHORT), ("refetch", ROWS), sent=ROWS).ok

    def test_two_losses_in_two_stages_are_told_apart(self) -> None:
        no_status = {"rows": [{"id": r["id"]} for r in SHORT["rows"]]}
        report = self.check(("limit", SHORT), ("project", no_status), sent=no_status)
        steps = {f.code: f.where["transition"]["first_changed"] for f in report.findings}
        assert steps == {"missing-record": "stage limit", "missing-field": "stage project"}

    def test_an_unreadable_stage_is_named_and_not_blamed(self) -> None:
        report = self.check(("odd", {1j: "x"}), ("limit", SHORT))
        assert report.findings[0].where["unreadable_stages"] == ["stage odd"]
        assert self.transition(report) == ("tool result", "stage limit")


class TestIncomplete:
    def codes(self, report: Report) -> list[str]:
        assert report.exit_code == 2
        return [e.code for e in report.errors]

    def test_nothing_recorded(self) -> None:
        assert self.codes(ContextRecorder().check()) == ["nothing-compared"]

    def test_a_result_that_cannot_be_captured(self) -> None:
        recorder = ContextRecorder()
        value = object()
        assert recorder.tool_result("c1", value, tool="t") is value
        recorder.request(chat(("c1", "{}")))
        assert self.codes(recorder.check()) == ["capture-unavailable"]

    def test_a_request_body_that_was_cut_off(self) -> None:
        recorder = ContextRecorder()
        recorder.tool_result("c1", ROWS, tool="t")
        recorder.request(json.dumps(chat(("c1", json.dumps(ROWS))))[:-5])
        assert "capture-unavailable" in self.codes(recorder.check())

    def test_an_unknown_body(self) -> None:
        recorder = ContextRecorder()
        recorder.tool_result("c1", ROWS, tool="t")
        recorder.request({"prompt": "text"})
        assert "unrecognized-request" in self.codes(recorder.check())

    def test_an_output_nobody_recorded(self) -> None:
        recorder = ContextRecorder()
        recorder.tool_result("c1", {}, tool="t")
        recorder.request(chat(("c1", "{}"), ("c2", "{}")))
        assert self.codes(recorder.check()) == ["uncaptured-result"]
        assert recorder.check(ContextPolicy(ignore_uncaptured=True)).ok

    def test_a_reused_call_id(self) -> None:
        recorder = ContextRecorder()
        recorder.tool_result("c1", {"a": 1}, tool="t")
        recorder.tool_result("c1", {"a": 1}, tool="t")
        recorder.request(chat(("c1", '{"a": 1}')))
        assert self.codes(recorder.check()) == ["ambiguous-call"]

    def test_two_outputs_for_one_call(self) -> None:
        recorder = ContextRecorder()
        recorder.tool_result("c1", {"a": 1}, tool="t")
        recorder.request(chat(("c1", '{"a": 1}'), ("c1", '{"a": 1}')))
        assert self.codes(recorder.check()) == ["ambiguous-call"]

    def test_an_output_without_a_call_id(self) -> None:
        recorder = ContextRecorder()
        recorder.tool_result("c1", {"a": 1}, tool="t")
        recorder.request({"messages": [{"role": "tool", "content": '{"a": 1}'}]})
        assert "unlabelled-output" in self.codes(recorder.check())

    def test_a_failed_call_is_not_described_as_delivered(self) -> None:
        recorder = ContextRecorder()
        recorder.tool_result("c1", ROWS, tool="t")
        recorder.call_failed("c1", tool="t")
        report = recorder.check()
        assert self.codes(report) == ["call-failed"]
        assert report.findings == ()
        assert report.details["calls"] == [
            {"trace_id": "default", "call_id": "c1", "tool": "t", "status": "failed"}
        ]

    def test_a_violation_and_an_error_are_both_kept(self) -> None:
        recorder = ContextRecorder()
        recorder.tool_result("c1", ROWS, tool="t")
        recorder.tool_result("c2", ROWS, tool="t")
        recorder.request(chat(("c1", json.dumps(SHORT)), ("c2", json.dumps(ROWS)), ("c3", "{}")))
        report = recorder.check()
        assert self.codes(report) == ["uncaptured-result"]
        assert codes(report) == [("missing-record", "$.rows[*]", 1)]


def test_a_tool_that_simply_failed_does_not_block_the_rest() -> None:
    recorder = ContextRecorder()
    recorder.tool_result("c1", ROWS, tool="t")
    recorder.call_failed("c2", tool="flaky")
    recorder.request(chat(("c1", json.dumps(ROWS)), ("c2", "error: timeout")))
    assert recorder.check().ok


class TestConcurrency:
    def test_parallel_calls_to_one_tool_are_matched_by_id_not_by_order(self) -> None:
        recorder = ContextRecorder()

        async def lookup(number: int) -> None:
            await asyncio.sleep(0.001 * (20 - number))  # finish in reverse
            recorder.tool_result(f"c{number}", {"number": number}, tool="lookup")

        async def run() -> None:
            await asyncio.gather(*(lookup(n) for n in range(20)))

        asyncio.run(run())
        assert [e.call_id for e in recorder.events] != [f"c{n}" for n in range(20)]
        recorder.request(chat(*((f"c{n}", json.dumps({"number": n})) for n in range(20))))
        assert recorder.check().ok

    def test_an_application_that_swaps_two_results_is_caught(self) -> None:
        recorder = ContextRecorder()
        for number in (1, 2):
            recorder.tool_result(f"c{number}", {"number": number}, tool="lookup")
        recorder.request(chat(("c1", '{"number": 2}'), ("c2", '{"number": 1}')))
        report = recorder.check()
        assert [(f.code, f.where["call_id"]) for f in report.findings] == [
            ("wrong-result", "c1"),
            ("wrong-result", "c2"),
        ]
        assert "c2" in report.findings[0].message

    def test_the_same_call_id_in_two_conversations_stays_apart(self) -> None:
        recorder = ContextRecorder()

        async def conversation(name: str, sent: Any) -> None:
            with recorder.trace(name):
                recorder.tool_result("c1", ROWS, tool="t")
                await asyncio.sleep(0)
                recorder.request(chat(("c1", json.dumps(sent))))

        async def run() -> None:
            await asyncio.gather(conversation("good", ROWS), conversation("bad", SHORT))

        asyncio.run(run())
        [finding] = recorder.check().findings
        assert finding.where["trace_id"] == "bad"

    def test_threads_do_not_lose_events(self) -> None:
        recorder = ContextRecorder()

        def work(number: int) -> None:
            trace = f"t{number % 5}"
            recorder.tool_result(f"c{number}", {"n": number}, tool="t", trace_id=trace)

        with ThreadPoolExecutor(8) as pool:
            list(pool.map(work, range(200)))
        for trace in range(5):
            outputs = [(f"c{n}", json.dumps({"n": n})) for n in range(200) if n % 5 == trace]
            recorder.request(chat(*outputs), trace_id=f"t{trace}")
        report = recorder.check()
        assert report.ok
        assert report.details["comparisons"] == 200


def test_common_python_types_are_captured() -> None:
    @dataclass
    class Order:
        placed: date
        tags: frozenset[str]

    recorder = ContextRecorder()
    recorder.tool_result("c1", {"order": Order(date(2026, 1, 2), frozenset({"b", "a"}))}, tool="t")
    recorder.request(chat(("c1", '{"order": {"placed": "2026-01-02", "tags": ["a", "b"]}}')))
    assert recorder.check().ok


def test_a_custom_converter_is_used_first() -> None:
    recorder = ContextRecorder(to_json=lambda value: {"complex": [value.real, value.imag]})
    recorder.tool_result("c1", 1 + 2j, tool="t")
    recorder.request(chat(("c1", '{"complex": [1.0, 2.0]}')))
    assert recorder.check().ok
