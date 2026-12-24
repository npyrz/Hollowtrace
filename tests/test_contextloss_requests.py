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


def gemini(
    calls: list[tuple[str | None, str]], responses: list[tuple[str | None, str, Any]]
) -> dict[str, Any]:
    def named(call_id: str | None, name: str, **rest: Any) -> dict[str, Any]:
        return {**({"id": call_id} if call_id else {}), "name": name, **rest}

    return {
        "contents": [
            {"role": "user", "parts": [{"text": "question"}]},
            {"role": "model", "parts": [{"functionCall": named(c, n, args={})} for c, n in calls]},
            {
                "role": "user",
                "parts": [{"functionResponse": named(c, n, response=r)} for c, n, r in responses],
            },
        ]
    }


def interaction(result: Any) -> dict[str, Any]:
    step = {"type": "function_result", "call_id": "c1", "name": "t", "result": result}
    return {"model": "example", "input": [step], "previous_interaction_id": "i1"}


def bedrock(*content: Any) -> dict[str, Any]:
    use = {"toolUse": {"toolUseId": "c1", "name": "t", "input": {}}}
    result = {"toolResult": {"toolUseId": "c1", "content": list(content)}}
    return {
        "messages": [
            {"role": "user", "content": [{"text": "question"}]},
            {"role": "assistant", "content": [use]},
            {"role": "user", "content": [result]},
        ]
    }


def ollama(*texts: str, calls: int | None = None, call_id: str | None = None) -> dict[str, Any]:
    """Without ``call_id``, this is what the Python client sends: it knows no IDs."""
    named = {"id": call_id} if call_id else {}
    call = {**named, "function": {"name": "t", "arguments": {}}}
    return {
        "messages": [
            {"role": "user", "content": "question"},
            {"role": "assistant", "tool_calls": [call] * (len(texts) if calls is None else calls)},
            *({"role": "tool", "tool_name": "t", "content": text} for text in texts),
        ]
    }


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
        lambda text: gemini([("c1", "t")], [("c1", "t", json.loads(text))]),
        lambda text: gemini([("c1", "t")], [(None, "t", {"result": json.loads(text)})]),
        lambda text: gemini([("c1", "t")], [(None, "t", {"output": text})]),
        lambda text: interaction([{"type": "text", "text": text}]),
        lambda text: interaction({"result": json.loads(text)}),
        lambda text: bedrock({"json": json.loads(text)}),
        lambda text: bedrock({"json": {"result": json.loads(text)}}),
        lambda text: bedrock({"text": text}),
        lambda text: ollama(text),
        lambda text: ollama(text, call_id="c1"),
    ],
    ids=[
        "chat",
        "chat-parts",
        "responses",
        "responses-parts",
        "anthropic",
        "anthropic-parts",
        "generic",
        "gemini",
        "gemini-wrapped-without-id",
        "gemini-wrapped-text",
        "gemini-interactions",
        "gemini-interactions-object",
        "bedrock-json",
        "bedrock-wrapped",
        "bedrock-text",
        "ollama",
        "ollama-id-in-call",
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


class TestGemini:
    def check(self, raw: Any, body: dict[str, Any], *others: str) -> Report:
        recorder = ContextRecorder()
        for call_id in ("c1", *others):
            recorder.tool_result(call_id, raw, tool="t")
        recorder.request(body)
        return recorder.check()

    @pytest.mark.parametrize("raw", [ROWS["rows"], "some text", 5, None])
    def test_a_wrapper_around_a_value_that_is_no_object_is_not_a_change(self, raw: Any) -> None:
        assert self.check(raw, gemini([("c1", "t")], [("c1", "t", {"anything": raw})])).ok

    def test_a_lost_neighbour_of_a_field_called_result_is_not_taken_for_a_wrapper(self) -> None:
        body = gemini([("c1", "t")], [("c1", "t", {"result": [1]})])
        assert codes(self.check({"result": [1], "total": 9}, body)) == [
            ("missing-field", "$.total", 1)
        ]

    def test_a_response_that_never_came_is_a_loss(self) -> None:
        assert codes(self.check(ROWS, gemini([("c1", "t")], []))) == [("missing-result", "$", 1)]

    @pytest.mark.parametrize(
        ("calls", "responses", "others"),
        [
            ([("c1", "t"), ("c2", "t")], [(None, "t", SHORT), (None, "t", {})], ["c2"]),
            ([("c1", "t")], [(None, "t", ROWS), (None, "t", ROWS)], []),
        ],
        ids=["two-calls", "two-responses"],
    )
    def test_a_response_that_fits_no_single_call_is_not_guessed(
        self, calls: Any, responses: Any, others: Any
    ) -> None:
        report = self.check(ROWS, gemini(calls, responses), *others)
        assert (report.exit_code, report.findings) == (2, ())
        assert {e.code for e in report.errors} == {"unlabelled-output"}

    def test_without_any_ids_the_content_decides(self) -> None:
        calls, answers = [(None, "t")] * 2, [(None, "t", ROWS)] * 2
        assert self.check(ROWS, gemini(calls, answers), "c2").ok

    def test_media_next_to_a_response_is_noted(self) -> None:
        body = gemini([("c1", "t")], [("c1", "t", ROWS)])
        body["contents"][2]["parts"][0]["functionResponse"]["parts"] = [{"inlineData": {}}]
        report = self.check(ROWS, body)
        assert (report.status, [n.code for n in report.notes]) == ("clean", ["other-media"])


SIDE = {"messages": [{"role": "user", "content": "Write a title"}]}


class TestSideRequests:
    """Requests that share the client but have nothing to do with the tool call."""

    def record(self, *requests: dict[str, Any]) -> ContextRecorder:
        recorder = ContextRecorder()
        recorder.tool_result("c1", ROWS, tool="t")
        for request in requests:
            recorder.request(request)
        return recorder

    @pytest.mark.parametrize("side", [SIDE, {"input": "Write a title"}], ids=["chat", "responses"])
    @pytest.mark.parametrize("history", ["paired", "first"])
    def test_one_before_the_delivery_is_a_note(self, side: Any, history: Any) -> None:
        report = self.record(side, chat(("c1", json.dumps(ROWS)))).check(
            ContextPolicy(history=history)
        )
        assert (report.status, [n.code for n in report.notes]) == ("clean", ["side-request"])
        assert report.details["comparisons"] == 1

    @pytest.mark.parametrize("history", ["paired", "first"])
    def test_it_does_not_hide_a_loss_in_the_real_request(self, history: Any) -> None:
        policy = ContextPolicy(history=history)
        cut = self.record(SIDE, chat(("c1", json.dumps(SHORT)))).check(policy)
        assert codes(cut) == [("missing-record", "$.rows[*]", 1)]
        gone = self.record(SIDE, chat(calls=["c1"])).check(policy)
        assert codes(gone) == [("missing-result", "$", 1)]
        assert gone.findings[0].where["requests"] == [2]

    def test_a_result_that_no_request_mentions_is_still_a_loss(self) -> None:
        assert codes(self.record(SIDE, SIDE).check()) == [("missing-result", "$", 1)]

    def test_the_strict_policy_still_requires_every_request(self) -> None:
        recorder = self.record(SIDE, chat(("c1", json.dumps(ROWS))))
        assert codes(recorder.check(ContextPolicy(history="all"))) == [("missing-result", "$", 1)]


@pytest.mark.parametrize("after", [[], [SIDE]], ids=["alone", "then-side-request"])
def test_a_result_in_an_unreadable_form_is_not_called_lost(after: Any) -> None:
    body = {"input": [{"type": "shell_call_output", "call_id": "c1", "output": []}]}
    recorder = ContextRecorder()
    recorder.tool_result("c1", ROWS, tool="t")
    for request in [body, *after]:
        recorder.request(request)
    report = recorder.check()
    assert (report.exit_code, report.findings) == (2, ())
    assert [e.code for e in report.errors] == ["unrecognized-request"]


def test_bedrock_media_and_several_blocks() -> None:
    recorder = ContextRecorder()
    recorder.tool_result("c1", ROWS["rows"], tool="t")
    recorder.request(bedrock(*({"json": row} for row in ROWS["rows"]), {"image": {}}))
    report = recorder.check()
    assert (report.status, [n.code for n in report.notes]) == ("clean", ["other-media"])


CUT = {"city": "Rome", "rows": [1]}


class TestWithoutCallIds:
    """Ollama's Python client has no call IDs, so the tool name and the content must do."""

    A, B, C = ({"city": city, "rows": [1, 2, 3]} for city in ("Oslo", "Rome", "Lima"))

    def check(self, results: list[Any], *bodies: dict[str, Any], **policy: Any) -> Report:
        recorder = ContextRecorder()
        for number, result in enumerate(results, 1):
            recorder.tool_result(f"c{number}", result, tool="t")
        for body in bodies:
            recorder.request(body)
        return recorder.check(ContextPolicy(**policy))

    def sent(self, *values: Any, calls: int | None = None) -> dict[str, Any]:
        return ollama(*map(json.dumps, values), calls=calls)

    def test_intact_results_are_matched_in_any_order(self) -> None:
        report = self.check([self.A, self.B, self.B], self.sent(self.B, self.A, self.B))
        assert (report.status, report.details["comparisons"]) == ("clean", 3)

    def test_the_only_changed_one_is_found_by_elimination(self) -> None:
        report = self.check([self.A, self.B, self.C], self.sent(self.C, CUT, self.A))
        assert codes(report) == [("missing-record", "$.rows[*]", 2)]
        assert report.findings[0].where["call_id"] == "c2"

    def test_two_changed_ones_are_not_guessed(self) -> None:
        report = self.check([self.A, self.B], self.sent(CUT, {"city": "Oslo"}))
        assert (report.exit_code, report.findings) == (2, ())
        assert [e.code for e in report.errors] == ["unlabelled-output"]

    def test_a_call_without_its_output_is_a_loss(self) -> None:
        report = self.check([self.A, self.B], self.sent(self.A, calls=2))
        assert codes(report) == [("missing-result", "$", 1)]
        assert report.findings[0].where["call_id"] == "c2"

    def test_which_of_two_outputs_is_missing_can_stay_open(self) -> None:
        report = self.check([self.A, self.B], self.sent(calls=1))
        assert (report.exit_code, report.findings) == (2, ())
        assert {e.code for e in report.errors} == {"unrecognized-request"}

    def test_a_trimmed_turn_is_a_note(self) -> None:
        report = self.check([self.A, self.B], self.sent(self.A, self.B), self.sent(self.B))
        assert (report.status, [n.code for n in report.notes]) == ("clean", ["history-trimmed"])

    def test_the_output_of_a_failed_call_is_not_taken_for_a_result(self) -> None:
        recorder = ContextRecorder()
        recorder.tool_result("c1", self.A, tool="t")
        recorder.call_failed("c2", tool="t")
        recorder.request(ollama("error: timeout", json.dumps(self.A)))
        assert recorder.check().ok
        recorder.request(ollama("error: timeout", json.dumps(CUT)))
        assert recorder.check().exit_code == 2

    def test_a_result_recorded_under_another_name_is_not_matched(self) -> None:
        recorder = ContextRecorder()
        recorder.tool_result("c1", self.A, tool="other")
        recorder.request(self.sent(self.A))
        report = recorder.check()
        assert [e.code for e in report.errors] == ["unlabelled-output"]

    def test_a_result_from_after_the_request_is_not_matched(self) -> None:
        recorder = ContextRecorder()
        recorder.tool_result("c1", self.A, tool="t")
        recorder.request(self.sent(self.A))
        recorder.tool_result("c2", self.A, tool="t")
        recorder.request(self.sent(self.A, self.A))
        assert recorder.check().ok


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

    @pytest.mark.parametrize("history", ["paired", "all"])
    @pytest.mark.parametrize(
        "continues",
        [
            {"thread": {"type": "continue", "previous_message_id": "msg_1"}},
            {"previous_message_id": "msg_1"},
        ],
    )
    def test_an_anthropic_thread_sends_only_new_messages(
        self, continues: dict[str, Any], history: Any
    ) -> None:
        block = {"type": "tool_result", "tool_use_id": "c1", "content": json.dumps(ROWS)}
        recorder = ContextRecorder()
        recorder.tool_result("c1", ROWS, tool="t")
        recorder.request({"messages": [{"role": "user", "content": [block]}], **continues})
        recorder.request({"messages": [{"role": "user", "content": "And now?"}], **continues})
        report = recorder.check(ContextPolicy(history=history))
        assert (report.status, report.notes) == ("clean", ())

    @pytest.mark.parametrize(
        "complete",
        [
            {"thread": {"type": "create"}},
            {"thread": "continue"},
            {"diagnostics": {"previous_message_id": "msg_1"}},
        ],
    )
    def test_a_complete_anthropic_request_must_still_carry_the_result(
        self, complete: dict[str, Any]
    ) -> None:
        call = {"type": "tool_use", "id": "c1", "name": "t", "input": {}}
        block = {"type": "tool_result", "tool_use_id": "c1", "content": json.dumps(ROWS)}
        asked = {"role": "assistant", "content": [call]}
        recorder = ContextRecorder()
        recorder.tool_result("c1", ROWS, tool="t")
        sent = {"role": "user", "content": [block]}
        recorder.request({"messages": [asked, sent], **complete})
        recorder.request({"messages": [asked], **complete})
        assert codes(recorder.check()) == [("missing-result", "$", 1)]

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
