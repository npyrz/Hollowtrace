"""Find tool outputs inside a serialized model request.

Three wire formats are recognized by shape: OpenAI Chat Completions, OpenAI Responses and
Anthropic Messages. Any other provider can be recorded in the ``tool_outputs`` form::

    {"tool_outputs": [{"call_id": "call_1", "content": "..."}], "tool_calls": ["call_1"]}
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class ToolOutput:
    """The content sent back for one tool call. Several text parts stay separate."""

    call_id: str
    parts: tuple[str, ...] = field(repr=False)
    has_other_media: bool = False


@dataclass(frozen=True, slots=True)
class RequestView:
    """What a request says about tool calls, independent of the provider."""

    format: str
    outputs: tuple[ToolOutput, ...]
    call_ids: frozenset[str]
    unlabelled_outputs: int = 0
    history_on_server: bool = False
    # IDs that appear in the body, but not in a call or output that was understood.
    unread_ids: frozenset[str] = frozenset()


def read_request(body: Any) -> RequestView | None:
    """Return a view of a model request, or None when the body is not one we recognize."""
    if not isinstance(body, dict):
        return None
    if isinstance(body.get("tool_outputs"), list):
        return _build("tool_outputs", _normalized(body), [])
    if isinstance(body.get("messages"), list):
        messages = [m for m in body["messages"] if isinstance(m, dict)]
        blocks = [
            block
            for message in messages
            for block in _blocks(message.get("content"))
            if block.get("type") in ("tool_use", "tool_result")
        ]
        if blocks:
            return _build("anthropic-messages", _anthropic(blocks), messages)
        return _build("openai-chat", _chat(messages), messages)
    if isinstance(body.get("input"), list | str):
        items = body["input"] if isinstance(body["input"], list) else []
        on_server = bool(body.get("previous_response_id") or body.get("conversation"))
        entries = _responses([i for i in items if isinstance(i, dict)])
        return _build("openai-responses", entries, items, history_on_server=on_server)
    return None


# An entry is either a call that the request mentions or an output that it carries.
_Entry = tuple[str, Any, Any]


def _build(
    name: str, entries: Iterator[_Entry], items: list[Any], *, history_on_server: bool = False
) -> RequestView:
    outputs: list[ToolOutput] = []
    calls: set[str] = set()
    unlabelled = 0
    for kind, call_id, content in entries:
        if not isinstance(call_id, str) or not call_id:
            unlabelled += kind == "output"
        elif kind == "call":
            calls.add(call_id)
        else:
            texts, other = _texts(content)
            outputs.append(ToolOutput(call_id, texts, other))
    unread = _ids(items) - calls - {output.call_id for output in outputs}
    return RequestView(
        name, tuple(outputs), frozenset(calls), unlabelled, history_on_server, frozenset(unread)
    )


def _ids(items: list[Any]) -> set[str]:
    """Every string stored under a key such as ``id``, ``call_id`` or ``toolUseId``."""
    found: set[str] = set()
    pending: list[Any] = [items]
    while pending:
        value = pending.pop()
        if isinstance(value, list):
            pending += value
        elif isinstance(value, dict):
            for key, member in value.items():
                if isinstance(member, dict | list):
                    pending.append(member)
                elif isinstance(member, str) and key.lower().endswith("id"):
                    found.add(member)
    return found


def _chat(messages: list[dict[str, Any]]) -> Iterator[_Entry]:
    for message in messages:
        for call in message.get("tool_calls") or ():
            if isinstance(call, dict):
                yield "call", call.get("id"), None
        if message.get("role") == "tool":
            yield "output", message.get("tool_call_id"), message.get("content")


def _anthropic(blocks: list[dict[str, Any]]) -> Iterator[_Entry]:
    for block in blocks:
        if block["type"] == "tool_use":
            yield "call", block.get("id"), None
        else:
            yield "output", block.get("tool_use_id"), block.get("content")


def _responses(items: list[dict[str, Any]]) -> Iterator[_Entry]:
    for item in items:
        if item.get("type") in ("function_call", "custom_tool_call"):
            yield "call", item.get("call_id"), None
        elif item.get("type") in ("function_call_output", "custom_tool_call_output"):
            yield "output", item.get("call_id"), item.get("output")


def _normalized(body: dict[str, Any]) -> Iterator[_Entry]:
    for call_id in body.get("tool_calls") or ():
        yield "call", call_id, None
    for output in body["tool_outputs"]:
        if isinstance(output, dict):
            yield "output", output.get("call_id"), output.get("content")


def _blocks(content: Any) -> list[dict[str, Any]]:
    return [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []


def _texts(content: Any) -> tuple[tuple[str, ...], bool]:
    if content is None:
        return (), False
    if isinstance(content, str):
        return (content,), False
    if not isinstance(content, list):
        return (), True
    texts, other = [], False
    for part in content:
        if isinstance(part, str):
            texts.append(part)
        elif isinstance(part, dict) and isinstance(part.get("text"), str):
            texts.append(part["text"])
        else:
            other = True
    return tuple(texts), other
