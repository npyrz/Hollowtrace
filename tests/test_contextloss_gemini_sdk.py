"""The real Gemini SDK, talking to an offline transport. We inspect the bytes it prepared."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from hollowtrace import ContextRecorder
from tests.helpers import codes

genai = pytest.importorskip("google.genai", reason="the integration tests need the dev extra")
httpx = pytest.importorskip("httpx2")

ORDERS = [{"order_id": n, "needs_review": n == 87} for n in range(1, 101)]


def _client(recorder: ContextRecorder) -> Any:
    def reply(_: Any) -> Any:
        content = {"role": "model", "parts": [{"text": "done"}]}
        return httpx.Response(200, json={"candidates": [{"content": content}], "totalTokens": 1})

    transport = httpx.MockTransport(reply)
    options = genai.types.HttpOptions(
        client_args={
            "transport": transport,
            "event_hooks": {"request": [recorder.on_http_request]},
        },
        async_client_args={
            "transport": transport,
            "event_hooks": {"request": [recorder.on_async_http_request]},
        },
    )
    return genai.Client(api_key="offline", http_options=options)


def _history(kept: int) -> list[Any]:
    types = genai.types
    call = types.FunctionCall(id="call_1", name="list_orders", args={})
    # The SDK's own helper leaves the call ID out.
    answer = types.Part.from_function_response(
        name="list_orders", response={"result": ORDERS[:kept]}
    )
    return [
        types.Content(role="user", parts=[types.Part(text="Which orders need review?")]),
        types.Content(role="model", parts=[types.Part(function_call=call)]),
        types.Content(role="user", parts=[answer]),
    ]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(("kept", "expected"), [(100, []), (40, [("missing-record", "$[*]", 60)])])
def test_generate_content(asynchronous: bool, kept: int, expected: Any) -> None:
    recorder = ContextRecorder()
    client = _client(recorder)
    recorder.tool_result("call_1", ORDERS, tool="list_orders")
    client.models.count_tokens(model="offline", contents="not a model request")
    if asynchronous:
        asyncio.run(client.aio.models.generate_content(model="offline", contents=_history(kept)))
    else:
        client.models.generate_content(model="offline", contents=_history(kept))
    report = recorder.check()
    assert codes(report) == expected
    assert (report.errors, report.notes) == ((), ())
    assert report.details["comparisons"] == 1
