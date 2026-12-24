"""The request hook with the real Anthropic SDK. Nothing leaves this process."""

from __future__ import annotations

import asyncio
import json

import httpx2
import pytest
from anthropic import (
    Anthropic,
    AsyncAnthropic,
    DefaultAsyncHttpxClient,
    DefaultHttpxClient,
    beta_tool,
)

from hollowtrace import ContextRecorder

ROWS = [{"id": n, "ok": True} for n in range(1, 6)]
MESSAGES = [
    {"role": "user", "content": "Are all rows ok?"},
    {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": "toolu_1", "name": "rows", "input": {}}],
    },
    {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "toolu_1", "content": json.dumps(ROWS[:3])}
        ],
    },
]


def answer(_: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(
        200,
        json={
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "m",
            "content": [{"type": "text", "text": "Yes."}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    )


def assert_two_rows_are_missing(recorder: ContextRecorder) -> None:
    report = recorder.check()
    assert [(f.code, f.count, f.where["call_id"]) for f in report.findings] == [
        ("missing-record", 2, "toolu_1")
    ]
    assert not report.errors


def test_sync_client() -> None:
    recorder = ContextRecorder()
    recorder.tool_result("toolu_1", ROWS, tool="rows")
    http = DefaultHttpxClient(
        transport=httpx2.MockTransport(answer),
        event_hooks={"request": [recorder.on_http_request]},
    )
    with Anthropic(api_key="not-used", http_client=http) as client:
        client.messages.create(model="m", max_tokens=16, messages=MESSAGES)
    assert_two_rows_are_missing(recorder)


def test_async_client() -> None:
    async def scenario() -> ContextRecorder:
        recorder = ContextRecorder()
        recorder.tool_result("toolu_1", ROWS, tool="rows")
        http = DefaultAsyncHttpxClient(
            transport=httpx2.MockTransport(answer),
            event_hooks={"request": [recorder.on_async_http_request]},
        )
        async with AsyncAnthropic(api_key="not-used", http_client=http) as client:
            await client.messages.create(model="m", max_tokens=16, messages=MESSAGES)
        return recorder

    assert_two_rows_are_missing(asyncio.run(scenario()))


@pytest.mark.parametrize("sent", [5, 3])
def test_the_tool_runner_continues_a_thread(sent: int) -> None:
    """It sends only new messages, so the calls of a wrapped tool come from the replies."""
    recorder = ContextRecorder()
    bodies = []

    def scripted(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        turn = len(bodies)
        reply = json.loads(answer(request).content) | {"id": f"msg_{turn}"}
        if turn < 3:
            call = {
                "type": "tool_use",
                "id": f"toolu_{turn}",
                "name": "rows",
                "input": {"page": turn},
            }
            reply |= {"content": [call], "stop_reason": "tool_use"}
        return httpx2.Response(200, json=reply)

    @recorder.tool(name="rows")
    def load(page: int) -> list[dict[str, object]]:
        return [row | {"page": page} for row in ROWS]

    @beta_tool
    def rows(page: int) -> str:
        """Load a page of rows."""
        return json.dumps(load(page)[:sent])

    http = DefaultHttpxClient(
        transport=httpx2.MockTransport(scripted),
        event_hooks={"request": [recorder.on_http_request]},
    )
    with Anthropic(api_key="not-used", http_client=http) as client:
        question = {"role": "user", "content": "Are all rows ok?"}
        runner = client.beta.messages.tool_runner(
            model="m", max_tokens=16, messages=[question], tools=[rows]
        )
        for message in runner:
            recorder.reply(message.model_dump(mode="json"))

    assert [body["thread"]["type"] for body in bodies] == ["create", "continue", "continue"]
    report = recorder.check()
    lost = [] if sent == 5 else [("toolu_1", 2), ("toolu_2", 2)]
    assert [(f.where["call_id"], f.count) for f in report.findings] == lost
    assert (report.errors, report.notes) == ((), ())
