"""The real boto3 and Ollama clients, stopped before anything leaves. We inspect the bytes."""

from __future__ import annotations

import asyncio
import io
import json
from typing import Any

import pytest

from hollowtrace import ContextRecorder
from tests.helpers import codes

boto3 = pytest.importorskip("boto3", reason="the integration tests need the dev extra")
ollama = pytest.importorskip("ollama")
httpx = pytest.importorskip("httpx")

ORDERS = [{"order_id": n, "needs_review": n == 87} for n in range(1, 101)]
CASES = pytest.mark.parametrize(
    ("kept", "expected"), [(100, []), (40, [("missing-record", "$[*]", 60)])]
)


class _Body(io.BytesIO):
    def stream(self, **_: Any) -> Any:
        yield self.read()


def _bedrock(recorder: ContextRecorder) -> Any:
    from botocore.awsrequest import AWSResponse

    def answer(request: Any, **_: Any) -> Any:
        message = {"role": "assistant", "content": [{"text": "done"}]}
        body = json.dumps({"output": {"message": message}, "stopReason": "end_turn"}).encode()
        return AWSResponse(request.url, 200, {"content-type": "application/json"}, _Body(body))

    client = boto3.client(
        "bedrock-runtime",
        region_name="us-east-1",
        aws_access_key_id="offline",
        aws_secret_access_key="offline",
    )
    client.meta.events.register("before-send.bedrock-runtime", recorder.on_aws_request)
    client.meta.events.register_last("before-send.bedrock-runtime", answer)
    return client


@CASES
@pytest.mark.parametrize("form", ["json", "text"])
def test_bedrock_converse(form: str, kept: int, expected: Any) -> None:
    recorder = ContextRecorder()
    client = _bedrock(recorder)
    recorder.tool_result("call_1", ORDERS, tool="list_orders")
    content = (
        {"json": {"orders": ORDERS[:kept]}}
        if form == "json"
        else {"text": json.dumps(ORDERS[:kept])}
    )
    call = {"toolUseId": "call_1", "name": "list_orders", "input": {}}
    client.converse(
        modelId="offline",
        messages=[
            {"role": "user", "content": [{"text": "Which orders need review?"}]},
            {"role": "assistant", "content": [{"toolUse": call}]},
            {
                "role": "user",
                "content": [{"toolResult": {"toolUseId": "call_1", "content": [content]}}],
            },
        ],
    )
    report = recorder.check()
    assert codes(report) == expected
    assert (report.errors, report.notes) == ((), ())


@CASES
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_ollama(asynchronous: bool, kept: int, expected: Any) -> None:
    recorder = ContextRecorder()

    def reply(_: Any) -> Any:
        message = {"role": "assistant", "content": "done"}
        return httpx.Response(200, json={"model": "m", "message": message, "embeddings": [[0.0]]})

    hook = recorder.on_async_http_request if asynchronous else recorder.on_http_request
    client = (ollama.AsyncClient if asynchronous else ollama.Client)(
        host="http://offline.invalid",
        transport=httpx.MockTransport(reply),
        event_hooks={"request": [hook]},
    )
    messages = [
        {"role": "user", "content": "Which orders need review?"},
        {
            "role": "assistant",
            "tool_calls": [{"function": {"name": "list_orders", "arguments": {}}}],
        },
        {"role": "tool", "tool_name": "list_orders", "content": json.dumps(ORDERS[:kept])},
    ]
    recorder.tool_result("first call", ORDERS, tool="list_orders")
    if asynchronous:

        async def run() -> None:
            await client.embed(model="m", input="not a model request")
            await client.chat(model="m", messages=messages)

        asyncio.run(run())
    else:
        client.embed(model="m", input="not a model request")
        client.chat(model="m", messages=messages)
    report = recorder.check()
    assert codes(report) == expected
    assert (report.errors, report.notes) == ((), ())
