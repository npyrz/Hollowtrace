"""``recorder.tool`` records runs without call IDs. The check finds the calls they belong to."""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from hollowtrace import ContextRecorder, Report
from hollowtrace.contextloss import check_events, read_trace
from tests.helpers import codes

openai = pytest.importorskip("openai", reason="the integration tests need the dev extra")
httpx = pytest.importorskip("httpx2")

Call = tuple[str, str, dict[str, Any]]


def chat(calls: list[Call], outputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "user", "content": "question"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(arguments)},
                    }
                    for call_id, name, arguments in calls
                ],
            },
            *(
                {"role": "tool", "tool_call_id": call_id, "content": json.dumps(value)}
                for call_id, value in outputs.items()
            ),
        ]
    }


def rows(city: str, count: int = 5) -> list[dict[str, Any]]:
    return [{"id": n, "city": city} for n in range(count)]


def statuses(report: Report) -> dict[str, str]:
    return {call["call_id"]: call["status"] for call in report.details["calls"]}


class TestTheWrapper:
    def test_it_does_not_change_the_function(self) -> None:
        recorder = ContextRecorder()

        @recorder.tool
        def lookup(city: str, limit: int = 5) -> list[Any]:
            """Find rows."""
            return rows(city, limit)

        assert lookup("Oslo", limit=2) == rows("Oslo", 2)
        assert (lookup.__name__, lookup.__doc__) == ("lookup", "Find rows.")
        assert list(inspect.signature(lookup).parameters) == ["city", "limit"]
        assert not inspect.iscoroutinefunction(lookup)

    def test_an_async_function_stays_one(self) -> None:
        recorder = ContextRecorder()

        @recorder.tool(name="search")
        async def lookup(city: str) -> list[Any]:
            await asyncio.sleep(0)
            return rows(city)

        assert inspect.iscoroutinefunction(lookup)
        assert asyncio.run(lookup("Oslo")) == rows("Oslo")
        assert recorder.events[0].tool == "search"

    @pytest.mark.parametrize("asynchronous", [False, True])
    def test_an_exception_passes_through(self, asynchronous: bool) -> None:
        recorder = ContextRecorder()

        def broken(city: str) -> None:
            raise LookupError(city)

        async def broken_async(city: str) -> None:
            raise LookupError(city)

        def run() -> None:
            if asynchronous:
                asyncio.run(recorder.tool(broken_async)("Oslo"))
            else:
                recorder.tool(broken)("Oslo")

        with pytest.raises(LookupError, match="Oslo"):
            run()
        recorder.request(
            chat([("c1", recorder.events[0].tool or "", {"city": "Oslo"})], {"c1": "x"})
        )
        report = recorder.check()
        assert statuses(report) == {"c1": "failed"}
        assert [e.code for e in report.errors] == ["nothing-compared"]

    def test_later_changes_to_arguments_and_results_do_not_matter(self) -> None:
        recorder = ContextRecorder()

        @recorder.tool
        def lookup(filters: dict[str, Any]) -> list[Any]:
            filters.clear()
            return rows("Oslo")

        result = lookup({"city": "Oslo"})
        del result[1:]
        recorder.request(chat([("c1", "lookup", {"filters": {"city": "Oslo"}})], {"c1": result}))
        assert codes(recorder.check()) == [("missing-record", "$[*]", 4)]


class TestMatching:
    def check(
        self, runs: list[tuple[dict[str, Any], Any]], calls: list[Call], outputs: dict[str, Any]
    ) -> Report:
        recorder = ContextRecorder()
        results = iter([result for _, result in runs])
        lookup = recorder.tool(name="lookup")(lambda **_: next(results))
        for arguments, _ in runs:
            lookup(**arguments)
        recorder.request(chat(calls, outputs))
        return recorder.check()

    def test_parallel_calls_are_told_apart_by_their_arguments(self) -> None:
        cities = ("Oslo", "Rome", "Lima")
        report = self.check(
            [({"city": c}, rows(c)) for c in reversed(cities)],
            [(c, "lookup", {"city": c}) for c in cities],
            {"Oslo": rows("Oslo"), "Rome": rows("Rome", 2), "Lima": rows("Lima", 4)},
        )
        assert {(f.where["call_id"], f.count) for f in report.findings} == {
            ("Rome", 3),
            ("Lima", 1),
        }
        assert not report.errors

    def test_identical_calls_with_identical_results(self) -> None:
        call = {"city": "Oslo"}
        report = self.check(
            [(call, rows("Oslo"))] * 2,
            [("c1", "lookup", call), ("c2", "lookup", call)],
            {"c1": rows("Oslo"), "c2": rows("Oslo", 1)},
        )
        assert statuses(report) == {"c1": "intact", "c2": "changed"}

    def test_identical_calls_with_different_results(self) -> None:
        calls: list[Call] = [("c1", "lookup", {}), ("c2", "lookup", {})]
        one, two = {"n": 1, "at": "9:00"}, {"n": 2, "at": "9:01"}
        # One arrived intact, so the other output can only belong to the other run.
        report = self.check([({}, one), ({}, two)], calls, {"c1": two, "c2": {"n": 1}})
        assert codes(report) == [("missing-field", "$.at", 1)]
        assert statuses(report) == {"c1": "intact", "c2": "changed"}
        # Both changed: nobody can say which is which.
        report = self.check([({}, one), ({}, two)], calls, {"c1": {"n": 1}, "c2": {"n": 2}})
        assert (report.exit_code, report.findings) == (2, ())
        assert [e.code for e in report.errors] == ["unmatched-run"]

    def test_a_repeated_run_needs_no_call_of_its_own(self) -> None:
        call = {"city": "Oslo"}
        report = self.check(
            [(call, rows("Oslo"))] * 3, [("c1", "lookup", call)], {"c1": rows("Oslo")}
        )
        assert report.ok

    @pytest.mark.parametrize("kept", [5, 2])
    def test_more_calls_than_runs(self, kept: int) -> None:
        # Something like a cache answered one of them, and nobody saw what it returned.
        calls: list[Call] = [("c1", "lookup", {}), ("c2", "lookup", {})]
        outputs = {"c1": rows("Oslo", 1), "c2": rows("Oslo", kept)}
        report = self.check([({}, rows("Oslo"))], calls, outputs)
        assert (report.exit_code, report.findings) == (2, ())

    @pytest.mark.parametrize(("kept", "code"), [(5, 0), (2, 2)])
    def test_a_retry_after_an_exception(self, kept: int, code: int) -> None:
        recorder = ContextRecorder()
        attempts = iter([TimeoutError(), rows("Oslo")])

        @recorder.tool
        def lookup() -> Any:
            if isinstance(answer := next(attempts), Exception):
                raise answer
            return answer

        with pytest.raises(TimeoutError):
            lookup()
        lookup()
        recorder.request(chat([("c1", "lookup", {})], {"c1": rows("Oslo", kept)}))
        report = recorder.check()
        assert (report.exit_code, report.findings) == (code, ())

    def test_arguments_the_application_adds_or_converts(self) -> None:
        report = self.check(
            [({"limit": 5, "session": object(), "tenant": 9}, rows("Oslo"))],
            [("c1", "lookup", {"limit": "5"})],
            {"c1": rows("Oslo", 4)},
        )
        assert codes(report) == [("missing-record", "$[*]", 1)]

    def test_a_run_with_other_arguments_is_not_taken_for_the_call(self) -> None:
        report = self.check(
            [({"city": "Rome"}, rows("Rome"))],
            [("c1", "lookup", {"city": "Oslo"})],
            {"c1": rows("Rome", 1)},
        )
        assert (report.exit_code, report.findings) == (2, ())
        assert {e.code for e in report.errors} == {"unmatched-run", "uncaptured-result"}

    def test_a_missing_result_is_still_a_loss(self) -> None:
        report = self.check([({}, rows("Oslo"))], [("c1", "lookup", {})], {})
        assert codes(report) == [("missing-result", "$", 1)]

    def test_a_run_that_no_request_follows(self) -> None:
        recorder = ContextRecorder()
        recorder.tool(name="lookup")(lambda: 1)()
        report = recorder.check()
        assert [e.code for e in report.errors] == ["unmatched-run"]

    def test_the_same_call_again_in_a_later_turn(self) -> None:
        recorder = ContextRecorder()
        results = iter([rows("Oslo"), rows("Oslo", 8)])
        lookup = recorder.tool(name="lookup")(lambda: next(results))
        lookup()
        recorder.request(chat([("c1", "lookup", {})], {"c1": rows("Oslo")}))
        lookup()
        history = {"c1": rows("Oslo"), "c2": rows("Oslo", 7)}
        recorder.request(chat([("c1", "lookup", {}), ("c2", "lookup", {})], history))
        report = recorder.check()
        assert codes(report) == [("missing-record", "$[*]", 1)]
        assert report.findings[0].where["call_id"] == "c2"

    def test_a_value_that_is_not_json(self) -> None:
        recorder = ContextRecorder()
        recorder.tool(name="lookup")(lambda: object())()
        recorder.request(chat([("c1", "lookup", {})], {"c1": 1}))
        assert "capture-unavailable" in {e.code for e in recorder.check().errors}

    def test_recorded_by_hand_as_well_the_first_one_is_the_raw_result(self) -> None:
        recorder = ContextRecorder()
        result = recorder.tool(name="lookup")(lambda: rows("Oslo"))()
        recorder.tool_result("c1", result[:3], tool="lookup")
        recorder.request(chat([("c1", "lookup", {})], {"c1": rows("Oslo", 3)}))
        [finding] = recorder.check().findings
        assert finding.where["transition"]["first_changed"] == "stage recorded result"


class TestProviders:
    """Each provider writes a call and its arguments in its own way."""

    ARGUMENTS = {"city": "Oslo"}  # noqa: RUF012

    @pytest.mark.parametrize(
        "body",
        [
            lambda a, r: {
                "messages": [
                    {"content": [{"type": "tool_use", "id": "c", "name": "t", "input": a}]},
                    {"content": [{"type": "tool_result", "tool_use_id": "c", "content": r}]},
                ]
            },
            lambda a, r: {
                "messages": [
                    {"content": [{"toolUse": {"toolUseId": "c", "name": "t", "input": a}}]},
                    {"content": [{"toolResult": {"toolUseId": "c", "content": [{"text": r}]}}]},
                ]
            },
            lambda a, r: {
                "contents": [
                    {"parts": [{"functionCall": {"id": "c", "name": "t", "args": a}}]},
                    {"parts": [{"functionResponse": {"name": "t", "response": {"result": r}}}]},
                ]
            },
            lambda a, r: {
                "input": [
                    {
                        "type": "function_call",
                        "call_id": "c",
                        "name": "t",
                        "arguments": json.dumps(a),
                    },
                    {"type": "function_call_output", "call_id": "c", "output": r},
                ]
            },
            lambda a, r: {
                "messages": [
                    {
                        "role": "assistant",
                        "tool_calls": [{"function": {"name": "t", "arguments": a}}],
                    },
                    {"role": "tool", "tool_name": "t", "content": r},
                ]
            },
        ],
        ids=["anthropic", "bedrock", "gemini", "responses", "ollama"],
    )
    @pytest.mark.parametrize(("kept", "code"), [(5, 0), (2, 1)])
    def test_a_request(self, body: Callable[..., Any], kept: int, code: int) -> None:
        recorder = ContextRecorder()
        recorder.tool(name="t")(lambda city: rows(city))("Oslo")
        recorder.request(body(self.ARGUMENTS, json.dumps(rows("Oslo", kept))))
        report = recorder.check()
        assert (report.exit_code, report.errors) == (code, ())

    @pytest.mark.parametrize(
        "reply",
        [
            {"output": [{"type": "function_call", "call_id": "c", "name": "t", "arguments": "{}"}]},
            {"steps": [{"type": "function_call", "id": "c", "name": "t", "arguments": {}}]},
            {"content": [{"type": "tool_use", "id": "c", "name": "t", "input": {}}]},
            {"candidates": [{"content": {"parts": [{"functionCall": {"id": "c", "name": "t"}}]}}]},
            {"output": {"message": {"content": [{"toolUse": {"toolUseId": "c", "name": "t"}}]}}},
            {"choices": [{"message": {"tool_calls": [{"id": "c", "function": {"name": "t"}}]}}]},
            {"message": {"tool_calls": [{"id": "c", "function": {"name": "t"}}]}},
        ],
        ids=["responses", "interactions", "anthropic", "gemini", "bedrock", "chat", "ollama"],
    )
    def test_a_reply_names_the_calls_that_a_request_leaves_out(self, reply: Any) -> None:
        def check(kept: int, *, with_reply: bool) -> Report:
            recorder = ContextRecorder()
            if with_reply:
                assert recorder.reply(reply) is reply
            recorder.tool(name="t")(lambda: rows("Oslo"))()
            output = json.dumps(rows("Oslo", kept))
            item = {"type": "function_call_output", "call_id": "c", "output": output}
            recorder.request({"input": [item], "previous_response_id": "r1"})
            return recorder.check()

        assert check(5, with_reply=True).ok
        assert codes(check(3, with_reply=True)) == [("missing-record", "$[*]", 2)]
        # Without it, an intact output still proves itself, and a changed one does not.
        assert check(5, with_reply=False).ok
        assert check(3, with_reply=False).exit_code == 2


def _stream(request: Any) -> Any:
    """Two identical calls and one more, their arguments in pieces, as the real API sends them."""
    body = json.loads(request.read())
    base = {"id": "1", "created": 0, "model": "offline", "object": "chat.completion.chunk"}
    if body["messages"][-1]["role"] == "tool":
        deltas: list[Any] = [{"role": "assistant", "content": "done"}]
    else:
        cities = enumerate(("Oslo", "Oslo", "Rome"))
        deltas = [
            delta
            for n, city in cities
            for delta in (
                {
                    "tool_calls": [
                        {
                            "index": n,
                            "id": f"c{n}",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": ""},
                        }
                    ]
                },
                {"tool_calls": [{"index": n, "function": {"arguments": '{"city": '}}]},
                {"tool_calls": [{"index": n, "function": {"arguments": f'"{city}"}}'}}]},
            )
        ]
    events = [
        {**base, "choices": [{"index": 0, "delta": d, "finish_reason": None}]} for d in deltas
    ]
    text = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
    return httpx.Response(200, text=text, headers={"content-type": "text/event-stream"})


def _assembled(chunks: Any) -> dict[str, Any]:
    """What every streaming agent does: put the pieces of the reply together."""
    calls: dict[int, dict[str, Any]] = {}
    for chunk in chunks:
        for piece in chunk.choices[0].delta.tool_calls or ():
            if piece.id:
                function = {"name": piece.function.name, "arguments": ""}
                calls[piece.index] = {"id": piece.id, "type": "function", "function": function}
            calls[piece.index]["function"]["arguments"] += piece.function.arguments
    return {"role": "assistant", "content": None, "tool_calls": list(calls.values())}


@pytest.mark.parametrize("mode", ["threads", "async"])
@pytest.mark.parametrize(("kept", "expected"), [(5, []), (2, [("missing-record", "$[*]", 3)])])
def test_a_streaming_agent_with_parallel_calls(mode: str, kept: int, expected: Any) -> None:
    recorder = ContextRecorder()

    def outputs(message: dict[str, Any], results: list[Any]) -> list[Any]:
        answers = [message]
        for call, result in zip(message["tool_calls"], results, strict=True):
            limit = kept if call["id"] == "c2" else 5
            content = json.dumps(result[:limit])
            answers.append({"role": "tool", "tool_call_id": call["id"], "content": content})
        return answers

    def arguments(message: dict[str, Any]) -> list[dict[str, Any]]:
        return [json.loads(call["function"]["arguments"]) for call in message["tool_calls"]]

    question: list[Any] = [{"role": "user", "content": "?"}]
    transport = httpx.MockTransport(_stream)
    if mode == "threads":
        lookup = recorder.tool(name="lookup")(rows)
        http = httpx.Client(
            transport=transport, event_hooks={"request": [recorder.on_http_request]}
        )
        create = openai.OpenAI(api_key="offline", http_client=http).chat.completions.create
        message = _assembled(create(model="offline", messages=question, stream=True))
        with ThreadPoolExecutor(3) as pool:
            results = list(pool.map(lambda a: lookup(**a), arguments(message)))
        messages = question + outputs(message, results)
        list(create(model="offline", messages=messages, stream=True))
    else:

        @recorder.tool(name="lookup")
        async def lookup_async(city: str) -> list[Any]:
            await asyncio.sleep(0.01 if city == "Oslo" else 0)
            return rows(city)

        async def run() -> None:
            http = httpx.AsyncClient(
                transport=transport, event_hooks={"request": [recorder.on_async_http_request]}
            )
            create = openai.AsyncOpenAI(api_key="offline", http_client=http).chat.completions.create
            chunks = [
                c async for c in await create(model="offline", messages=question, stream=True)
            ]
            message = _assembled(chunks)
            results = await asyncio.gather(*(lookup_async(**a) for a in arguments(message)))
            messages = question + outputs(message, results)
            async for _ in await create(model="offline", messages=messages, stream=True):
                pass

        asyncio.run(run())
    report = recorder.check()
    assert codes(report) == expected
    assert not report.errors
    assert {f.where["call_id"] for f in report.findings} <= {"c2"}
    assert report.details["comparisons"] == 3


def test_a_saved_trace_keeps_runs_and_replies(tmp_path: Path) -> None:
    recorder = ContextRecorder()
    recorder.reply({"content": [{"type": "tool_use", "id": "c1", "name": "lookup", "input": {}}]})
    recorder.tool(name="lookup")(lambda: rows("Oslo"))()
    recorder.request(chat([("c1", "lookup", {})], {"c1": rows("Oslo", 3)}))
    path = recorder.save(tmp_path / "run.trace.jsonl", include_raw_values=True)
    assert codes(check_events(read_trace(path))) == [("missing-record", "$[*]", 2)]
