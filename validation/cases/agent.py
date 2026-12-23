"""A deterministic tool-calling agent that talks to the real OpenAI SDK offline.

The "model" is a Python generator. It sees nothing except the request body the SDK prepared,
so whatever the application drops is gone for the model too.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx2
import openai

from hollowtrace import ContextRecorder


@dataclass(frozen=True)
class Call:
    """One tool call the scripted model asks for."""

    call_id: str
    tool: str
    arguments: dict[str, Any] = field(default_factory=dict)


class View:
    """What the model can see: the tool results inside one outgoing request."""

    def __init__(self, body: dict[str, Any]) -> None:
        self._results = {
            message["tool_call_id"]: message["content"]
            for message in body["messages"]
            if message["role"] == "tool"
        }

    def result(self, call_id: str) -> Any:
        """The parsed result, or None if this request does not carry it."""
        content = self._results.get(call_id)
        if content is None:
            return None
        try:
            return json.loads(content)
        except ValueError:
            return content


Script = Generator["list[Call] | str", View, None]
Tools = Callable[[str, dict[str, Any]], Any]
Forward = Callable[[Call, Any], Any]
Prepare = Callable[[list[dict[str, Any]]], list[dict[str, Any]]]


@dataclass
class Conversation:
    """What happened, next to the recorder that watched it."""

    recorder: ContextRecorder
    answers: list[str] = field(default_factory=list)
    actions: list[dict[str, Any]] = field(default_factory=list)


def converse(
    script: Script,
    questions: Sequence[str],
    tools: Tools,
    *,
    forward: Forward = lambda _, result: result,
    prepare: Prepare = lambda messages: messages,
) -> Conversation:
    """Answer each question with the scripted model.

    ``forward`` is the application's middleware for one tool result. ``prepare`` is its last
    step before a request, where real applications trim history.
    """
    started = False

    def model(request: httpx2.Request) -> httpx2.Response:
        nonlocal started
        view = View(json.loads(request.content))
        reply = script.send(view) if started else next(script)
        started = True
        return httpx2.Response(200, json=_completion(reply))

    recorder = ContextRecorder()
    talk = Conversation(recorder)
    with httpx2.Client(
        transport=httpx2.MockTransport(model),
        event_hooks={"request": [recorder.on_http_request]},
    ) as http:
        client = openai.OpenAI(
            api_key="offline", base_url="https://offline.invalid/v1", http_client=http
        )
        messages: list[Any] = []
        for question in questions:
            messages.append({"role": "user", "content": question})
            while True:
                completion = client.chat.completions.create(
                    model="scripted", messages=prepare(messages)
                )
                answer = completion.choices[0].message
                messages.append(answer.model_dump(exclude_none=True))
                if not answer.tool_calls:
                    talk.answers.append(answer.content or "")
                    break
                for requested in answer.tool_calls:
                    call = Call(
                        requested.id,
                        requested.function.name,
                        json.loads(requested.function.arguments),
                    )
                    talk.actions.append({"tool": call.tool, "arguments": call.arguments})
                    raw = tools(call.tool, call.arguments)
                    recorder.tool_result(call.call_id, raw, tool=call.tool)
                    sent = forward(call, json.loads(json.dumps(raw)))
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.call_id,
                            "content": sent if isinstance(sent, str) else json.dumps(sent),
                        }
                    )
    return talk


def _completion(reply: list[Call] | str) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": None}
    if isinstance(reply, str):
        message["content"] = reply
    else:
        message["tool_calls"] = [
            {
                "id": call.call_id,
                "type": "function",
                "function": {"name": call.tool, "arguments": json.dumps(call.arguments)},
            }
            for call in reply
        ]
    return {
        "id": "chatcmpl-offline",
        "object": "chat.completion",
        "created": 0,
        "model": "scripted",
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "stop" if isinstance(reply, str) else "tool_calls",
            }
        ],
    }


class Recording:
    """Answers tool calls from a frozen recording of the upstream simulator, in order."""

    def __init__(self, calls: Sequence[dict[str, Any]]) -> None:
        self._results: dict[str, list[Any]] = defaultdict(list)
        for call in calls:
            self._results[_key(call["tool"], call["arguments"])].append(call["result"])

    def __call__(self, tool: str, arguments: dict[str, Any]) -> Any:
        return self._results[_key(tool, arguments)].pop(0)


class Capture:
    """Wraps live tools and keeps what they returned, to compare it with a recording."""

    def __init__(self, tools: Tools) -> None:
        self._tools = tools
        self.calls: list[dict[str, Any]] = []

    def __call__(self, tool: str, arguments: dict[str, Any]) -> Any:
        result = self._tools(tool, arguments)
        self.calls.append({"tool": tool, "arguments": arguments, "result": result})
        return result


def _key(tool: str, arguments: dict[str, Any]) -> str:
    return f"{tool} {json.dumps(arguments, sort_keys=True)}"
