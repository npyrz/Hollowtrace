"""The real OpenAI SDK, talking to an offline transport. We inspect the bytes it prepared."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from hollowtrace import ContextRecorder
from tests.helpers import codes

openai = pytest.importorskip("openai", reason="the integration tests need the dev extra")
httpx = pytest.importorskip("httpx2")

ORDERS = {"orders": [{"order_id": n, "needs_review": n == 87} for n in range(1, 101)]}


def _completion(tool_calls: list[dict[str, Any]] | None) -> dict[str, Any]:
    message = {"role": "assistant", "content": None if tool_calls else "done"}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "offline",
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if tool_calls else "stop",
            }
        ],
    }


def _reply(request: Any) -> Any:
    """Ask for two parallel calls to the same tool, then finish."""
    body = json.loads(request.content)
    if any(m["role"] == "tool" for m in body["messages"]):
        return httpx.Response(200, json=_completion(None))
    calls = [
        {
            "id": f"call_{region}",
            "type": "function",
            "function": {"name": "list_orders", "arguments": json.dumps({"region": region})},
        }
        for region in ("east", "west")
    ]
    return httpx.Response(200, json=_completion(calls))


def _tool_message(call_id: str, result: Any) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call_id, "content": json.dumps(result)}


@pytest.mark.parametrize(
    ("limit", "expected"), [(100, []), (40, [("missing-record", "$.orders[*]", 60)])]
)
def test_sync_client(limit: int, expected: list[tuple[str, str, int]]) -> None:
    recorder = ContextRecorder()
    client = openai.OpenAI(
        api_key="offline",
        http_client=httpx.Client(
            transport=httpx.MockTransport(_reply),
            event_hooks={"request": [recorder.on_http_request]},
        ),
    )
    messages: list[Any] = [{"role": "user", "content": "Which orders need review?"}]
    answer = client.chat.completions.create(model="offline", messages=messages).choices[0].message
    messages.append(answer.model_dump(exclude_none=True))
    for call in answer.tool_calls:
        result = recorder.tool_result(call.id, ORDERS, tool=call.function.name)
        kept = limit if call.id == "call_west" else 100
        messages.append(_tool_message(call.id, {"orders": result["orders"][:kept]}))
    client.chat.completions.create(model="offline", messages=messages)

    report = recorder.check()
    assert codes(report) == expected
    assert all(f.where["call_id"] == "call_west" for f in report.findings)
    assert report.details["comparisons"] == 2
    # The captured request is what the SDK serialized, including fields it added itself.
    sent = recorder.events[-1].value()
    assert sent["model"] == "offline"
    assert sent["messages"][-1]["tool_call_id"] == "call_west"


def test_async_client_with_overlapping_conversations() -> None:
    recorder = ContextRecorder()

    async def conversation(client: Any, name: str, kept: int) -> None:
        with recorder.trace(name):
            messages: list[Any] = [{"role": "user", "content": name}]
            answer = (
                (await client.chat.completions.create(model="offline", messages=messages))
                .choices[0]
                .message
            )
            messages.append(answer.model_dump(exclude_none=True))
            for call in answer.tool_calls:
                recorder.tool_result(call.id, ORDERS, tool=call.function.name)
                messages.append(_tool_message(call.id, {"orders": ORDERS["orders"][:kept]}))
            await client.chat.completions.create(model="offline", messages=messages)

    async def run() -> None:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(_reply),
            event_hooks={"request": [recorder.on_async_http_request]},
        ) as http_client:
            client = openai.AsyncOpenAI(api_key="offline", http_client=http_client)
            await asyncio.gather(conversation(client, "a", 100), conversation(client, "b", 99))

    asyncio.run(run())
    report = recorder.check()
    assert {f.where["trace_id"] for f in report.findings} == {"b"}
    assert sum(f.count for f in report.findings) == 2


def test_requests_that_are_not_model_requests_are_ignored() -> None:
    recorder = ContextRecorder()
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={})),
        event_hooks={"request": [recorder.on_http_request]},
    ) as client:
        client.get("https://example.invalid/v1/models")
        client.post("https://example.invalid/v1/embeddings", json={"input": "text"})
        client.post("https://example.invalid/v1/messages/count_tokens", json={"messages": []})
        client.post("https://example.invalid/upload", content=b"\x00\x01")
    assert recorder.events == ()
