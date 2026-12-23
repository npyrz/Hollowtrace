"""Check that every order reaches the model. Runs offline, with the real SDK.

hollowtrace contextloss check_context.py:run --config hollowtrace.toml
"""

from __future__ import annotations

import json

import httpx2  # the HTTP library that the OpenAI SDK is built on
from agent import answer
from openai import DefaultHttpxClient, OpenAI

from hollowtrace import ContextRecorder


def scripted_model(request: httpx2.Request) -> httpx2.Response:
    """Stands in for the API: ask for the tool once, then answer."""
    asked = any(m["role"] == "tool" for m in json.loads(request.content)["messages"])
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "list_orders", "arguments": '{"customer": "ACME"}'},
    }
    message = (
        {"role": "assistant", "content": "Done."}
        if asked
        else {
            "role": "assistant",
            "content": None,
            "tool_calls": [call],
        }
    )
    choice = {"index": 0, "message": message, "finish_reason": "stop" if asked else "tool_calls"}
    body = {"id": "1", "object": "chat.completion", "created": 0, "model": "m", "choices": [choice]}
    return httpx2.Response(200, json=body)


def run(recorder: ContextRecorder) -> None:
    http = DefaultHttpxClient(
        transport=httpx2.MockTransport(scripted_model),
        event_hooks={"request": [recorder.on_http_request]},  # sees the exact bytes sent
    )
    with http:
        client = OpenAI(api_key="not-used", http_client=http)
        answer(
            client,
            "Which orders need review?",
            on_tool_result=lambda call_id, tool, raw: recorder.tool_result(call_id, raw, tool=tool),
        )
