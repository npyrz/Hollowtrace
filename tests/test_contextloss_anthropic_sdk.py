"""The request hook with the real Anthropic SDK. Nothing leaves this process."""

from __future__ import annotations

import asyncio
import json

import httpx2
from anthropic import (
    Anthropic,
    AsyncAnthropic,
    DefaultAsyncHttpxClient,
    DefaultHttpxClient,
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
