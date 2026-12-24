"""Find tool outputs inside a serialized model request.

These wire formats are recognized by shape: OpenAI Chat Completions and Responses, Anthropic
Messages, Gemini generateContent and Interactions, Bedrock Converse and Ollama chat. Any other
provider can be recorded in the ``tool_outputs`` form::

    {"tool_outputs": [{"call_id": "call_1", "content": "..."}], "tool_calls": ["call_1"]}
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Any


@dataclass(frozen=True, slots=True)
class ToolOutput:
    """The content sent back for one tool call. Several text parts stay separate."""

    call_id: str
    parts: tuple[str, ...] = field(repr=False)
    has_other_media: bool = False
    # Set when the content is an object with one member, which may only be there as a wrapper.
    wrapper: tuple[str, str] | None = field(default=None, repr=False)

    def parts_for(self, raw: Any) -> tuple[str, ...]:
        """The text to compare with ``raw``, without a wrapper that the API made necessary.

        Gemini only accepts objects, so a list travels as ``{"result": [...]}``.
        """
        if self.wrapper is None:
            return self.parts
        key, inner = self.wrapper
        if isinstance(raw, dict) and (key in raw or key not in ("result", "output")):
            return self.parts
        return (inner,)


@dataclass(frozen=True, slots=True)
class SeenCall:
    """A call as the model asked for it. ``arguments`` is None if they cannot be read."""

    call_id: str
    name: str
    arguments: Mapping[str, Any] | None = field(default=None, repr=False)


@dataclass(frozen=True, slots=True)
class RequestView:
    """What a request says about tool calls, independent of the provider."""

    format: str
    outputs: tuple[ToolOutput, ...]
    call_ids: frozenset[str]
    # Outputs that carry no ID, each with the name of its tool if the request has that.
    loose_outputs: tuple[tuple[str | None, ToolOutput], ...] = ()
    # How many calls without an ID the request mentions, by tool name.
    loose_calls: Mapping[str, int] = field(default_factory=dict)
    history_on_server: bool = False
    # IDs that appear in the body, but not in a call or output that was understood.
    unread_ids: frozenset[str] = frozenset()
    # The calls whose name is known. ``call_ids`` has the others as well.
    calls: tuple[SeenCall, ...] = ()


def read_reply(body: Any) -> tuple[SeenCall, ...]:
    """The tool calls in a model's reply. It has the shape that the next request sends back."""
    if not isinstance(body, dict):
        return ()
    output, message = body.get("output"), body.get("message")
    if isinstance(choices := body.get("choices"), list):  # OpenAI Chat Completions
        request: Any = {"messages": [c.get("message") for c in _blocks(choices)]}
    elif isinstance(candidates := body.get("candidates"), list):  # Gemini
        request = {"contents": [c.get("content") for c in _blocks(candidates)]}
    elif isinstance(output, dict):  # Bedrock
        request = {"messages": [output.get("message")]}
    elif isinstance(output, list):  # OpenAI Responses
        request = {"input": output}
    elif isinstance(steps := body.get("steps"), list):  # Gemini Interactions
        request = {"input": steps}
    else:  # Ollama, Anthropic, or a message by itself
        request = {"messages": [message if isinstance(message, dict) else body]}
    view = read_request(request)
    return view.calls if view else ()


def read_request(body: Any) -> RequestView | None:
    """Return a view of a model request, or None when the body is not one we recognize."""
    if not isinstance(body, dict):
        return None
    if isinstance(body.get("tool_outputs"), list):
        return _build("tool_outputs", _normalized(body), [])
    if isinstance(body.get("messages"), list):
        messages = [m for m in body["messages"] if isinstance(m, dict)]
        blocks = [block for message in messages for block in _blocks(message.get("content"))]
        # An Anthropic message thread. After its first request, only new messages are sent. Claude
        # Code also names the previous message without a thread. The same name in "diagnostics"
        # means nothing here, because it comes with complete requests as well.
        thread = _member(body, "thread") or {}
        on_server = thread.get("type") == "continue" or bool(body.get("previous_message_id"))
        if any(block.get("type") in ("tool_use", "tool_result") for block in blocks):
            entries = _anthropic(blocks)
            return _build("anthropic-messages", entries, messages, history_on_server=on_server)
        if any("toolUse" in block or "toolResult" in block for block in blocks):
            return _build("bedrock-converse", _bedrock(blocks), messages)
        entries = _by_name(_chat_turns(messages))
        return _build("openai-chat", entries, messages, history_on_server=on_server)
    if isinstance(body.get("contents"), list | dict | str):
        contents = body["contents"] if isinstance(body["contents"], list) else [body["contents"]]
        turns = [c for c in contents if isinstance(c, dict)]
        cached = bool(body.get("cachedContent"))
        return _build("gemini", _by_name(_gemini_turns(turns)), turns, history_on_server=cached)
    if isinstance(body.get("input"), list | str):
        items = body["input"] if isinstance(body["input"], list) else []
        on_server = any(
            body.get(key)
            for key in ("previous_response_id", "conversation", "previous_interaction_id")
        )
        entries = _responses([i for i in items if isinstance(i, dict)])
        return _build("openai-responses", entries, items, history_on_server=on_server)
    return None


@dataclass(frozen=True, slots=True)
class _Call:
    """A call that the request mentions."""

    call_id: Any
    name: Any = None
    arguments: Any = field(default=None, repr=False)


@dataclass(frozen=True, slots=True)
class _Output:
    """An output that the request carries. ``media`` means that images or files are with it."""

    call_id: Any
    content: Any = field(repr=False)
    name: Any = None
    media: bool = False


def _build(
    name: str,
    entries: Iterable[_Call | _Output],
    items: list[Any],
    *,
    history_on_server: bool = False,
) -> RequestView:
    outputs: list[ToolOutput] = []
    calls: set[str] = set()
    named: list[SeenCall] = []
    loose: list[tuple[str | None, ToolOutput]] = []
    loose_calls: Counter[str] = Counter()
    for entry in entries:
        call_id = entry.call_id if isinstance(entry.call_id, str) else ""
        tool = entry.name if isinstance(entry.name, str) and entry.name else None
        if isinstance(entry, _Output):
            if call_id:
                outputs.append(_read(entry, call_id))
            else:
                loose.append((tool, _read(entry, "")))
        elif call_id:
            calls.add(call_id)
            if tool:
                named.append(SeenCall(call_id, tool, _arguments(entry.arguments)))
        elif tool:
            loose_calls[tool] += 1
    unread = _ids(items) - calls - {output.call_id for output in outputs}
    return RequestView(
        name,
        tuple(outputs),
        frozenset(calls),
        tuple(loose),
        loose_calls,
        history_on_server,
        frozenset(unread),
        tuple(named),
    )


def _arguments(value: Any) -> Mapping[str, Any] | None:
    """Some providers send the arguments as an object, others as JSON text."""
    if isinstance(value, str):
        try:
            value = json.loads(value or "{}")
        except (ValueError, RecursionError):
            return None
    return value if isinstance(value, dict) else None


def _read(entry: _Output, call_id: str) -> ToolOutput:
    value = entry.content
    if not isinstance(value, dict):
        texts, other = _texts(value)
        return ToolOutput(call_id, texts, other or entry.media)
    wrapper = None
    if len(value) == 1:
        [(key, inner)] = value.items()
        wrapper = (key, inner if isinstance(inner, str) else json.dumps(inner))
    return ToolOutput(call_id, (json.dumps(value),), entry.media, wrapper)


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


# The turns of a conversation: calls, then the outputs that answer them.
_Turn = tuple[list[_Call], list[_Output]]


def _by_name(turns: Iterable[_Turn]) -> Iterator[_Call | _Output]:
    """Give an output without an ID the one of its call, if only one call can be meant.

    That is the case when its turn has a single unanswered call and a single output without an
    ID for that tool. Anything else would be a guess.
    """
    for calls, outputs in turns:
        yield from calls
        answered = [output.call_id for output in outputs if output.call_id]
        for output in outputs:
            if output.call_id or not output.name:
                yield output
                continue
            waiting = [c for c in calls if c.name == output.name and c.call_id not in answered]
            alike = sum(not o.call_id and o.name == output.name for o in outputs)
            yield (
                replace(output, call_id=waiting[0].call_id)
                if len(waiting) == alike == 1
                else (output)
            )


def _chat_turns(messages: list[dict[str, Any]]) -> Iterator[_Turn]:
    """OpenAI Chat Completions, and Ollama, which names the tool and may leave out the ID."""
    turn: _Turn = ([], [])
    for message in messages:
        calls = _blocks(message.get("tool_calls"))
        if calls:
            yield turn
            functions = [(c.get("id"), _member(c, "function") or {}) for c in calls]
            turn = ([_Call(i, f.get("name"), f.get("arguments")) for i, f in functions], [])
        if message.get("role") == "tool":
            tool = message.get("tool_name")
            turn[1].append(_Output(message.get("tool_call_id"), message.get("content"), tool))
    yield turn


def _anthropic(blocks: list[dict[str, Any]]) -> Iterator[_Call | _Output]:
    for block in blocks:
        if block.get("type") == "tool_use":
            yield _Call(block.get("id"), block.get("name"), block.get("input"))
        elif block.get("type") == "tool_result":
            yield _Output(block.get("tool_use_id"), block.get("content"))


def _bedrock(blocks: list[dict[str, Any]]) -> Iterator[_Call | _Output]:
    for block in blocks:
        if call := _member(block, "toolUse"):
            yield _Call(call.get("toolUseId"), call.get("name"), call.get("input"))
        elif result := _member(block, "toolResult"):
            parts = _blocks(result.get("content"))
            texts = [
                p["json"] if "json" in p else p["text"] for p in parts if {"json", "text"} & {*p}
            ]
            content = texts if len(texts) != 1 else texts[0]
            if not isinstance(content, dict | str):
                content = [t if isinstance(t, str) else json.dumps(t) for t in texts]
            yield _Output(result.get("toolUseId"), content, media=len(texts) < len(parts))


def _gemini_turns(contents: list[dict[str, Any]]) -> Iterator[_Turn]:
    turn: _Turn = ([], [])
    for content in contents:
        parts = _blocks(content.get("parts"))
        calls = [c for p in parts if (c := _member(p, "functionCall", "function_call"))]
        if calls:
            yield turn
            turn = ([_Call(c.get("id"), c.get("name"), c.get("args")) for c in calls], [])
        for part in parts:
            if answer := _member(part, "functionResponse", "function_response"):
                sent, media = answer.get("response"), bool(answer.get("parts"))
                turn[1].append(_Output(answer.get("id"), sent, answer.get("name"), media))
    yield turn


def _member(part: dict[str, Any], *names: str) -> dict[str, Any] | None:
    return next((part[name] for name in names if isinstance(part.get(name), dict)), None)


def _responses(items: list[dict[str, Any]]) -> Iterator[_Call | _Output]:
    for item in items:
        if item.get("type") in ("function_call", "custom_tool_call"):
            arguments = item.get("arguments", item.get("input"))
            yield _Call(item.get("call_id") or item.get("id"), item.get("name"), arguments)
        elif item.get("type") == "function_result":  # Gemini Interactions
            yield _Output(item.get("call_id"), item.get("result"))
        elif item.get("type") in ("function_call_output", "custom_tool_call_output"):
            yield _Output(item.get("call_id"), item.get("output"))


def _normalized(body: dict[str, Any]) -> Iterator[_Call | _Output]:
    calls = body.get("tool_calls")
    for call in calls if isinstance(calls, list) else ():
        if isinstance(call, dict):
            yield _Call(call.get("id"), call.get("name"), call.get("arguments"))
        else:
            yield _Call(call)
    for output in body["tool_outputs"]:
        if isinstance(output, dict):
            yield _Output(output.get("call_id"), output.get("content"))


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
