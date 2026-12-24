"""Record a LangChain or LangGraph agent through its callbacks.

Needs ``langchain-core``, which every LangChain agent has. Nothing else in Hollowtrace imports
this module::

    from hollowtrace.langchain import ContextCallback

    agent.invoke(question, {"callbacks": [ContextCallback(recorder)]})
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from hollowtrace.contextloss import ContextRecorder


class ContextCallback(BaseCallbackHandler):
    """Records every tool result and every list of messages that goes to a chat model.

    A result is recorded as the tool returned it, before middleware or graph nodes see it. The
    messages are recorded as the model class gets them, whichever provider that is.

    Conversations are told apart by LangGraph's ``thread_id``. An open ``recorder.trace(...)``
    block takes precedence.

    Pass ``requests=False`` if an HTTP hook of the recorder already sees the requests.
    """

    # LangChain would otherwise run a handler in a worker thread, where order is not certain.
    run_inline = True

    def __init__(self, recorder: ContextRecorder, *, requests: bool = True) -> None:
        self.recorder = recorder
        self._requests = requests
        self._running: dict[UUID, tuple[str, str | None]] = {}

    def on_tool_start(
        self,
        serialized: dict[str, Any] | None,
        input_str: str,
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        name = kwargs.get("name") or (serialized or {}).get("name") or "tool"
        self._running[run_id] = (str(name), self._trace_id(metadata))

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        name, trace_id = self._running.pop(run_id, ("tool", self._trace_id(None)))
        for message in _tool_messages(output):
            self.recorder.tool_result(
                message.tool_call_id, _text(message), tool=message.name or name, trace_id=trace_id
            )

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        name, trace_id = self._running.pop(run_id, ("tool", self._trace_id(None)))
        if call_id := kwargs.get("tool_call_id"):
            self.recorder.call_failed(call_id, tool=name, trace_id=trace_id)

    def on_chat_model_start(
        self,
        serialized: dict[str, Any] | None,
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if self._requests:
            for conversation in messages:
                self.recorder.request(_request(conversation), trace_id=self._trace_id(metadata))

    def _trace_id(self, metadata: dict[str, Any] | None) -> str | None:
        thread = (metadata or {}).get("thread_id")
        if not self._requests or thread is None or self.recorder.in_trace:
            return None  # the recorder's own
        return str(thread)


def _tool_messages(output: Any) -> Iterator[ToolMessage]:
    """The messages in what a tool gave back: one, several, or the update of a ``Command``."""
    if isinstance(output, ToolMessage):
        yield output
    elif isinstance(output, list | tuple):
        for item in output:
            yield from _tool_messages(item)
    elif isinstance(update := getattr(output, "update", None), dict):
        yield from _tool_messages(update.get("messages"))


def _text(message: ToolMessage) -> str:
    if isinstance(message.content, str):
        return message.content
    texts = [part if isinstance(part, str) else part.get("text") for part in message.content]
    return "\n".join(text for text in texts if isinstance(text, str))


def _request(conversation: list[BaseMessage]) -> dict[str, Any]:
    """The part of a request that ContextLoss needs, in its neutral format."""
    calls = []
    outputs = []
    for message in conversation:
        if isinstance(message, AIMessage):
            calls += [
                {"id": call["id"], "name": call["name"], "arguments": call["args"]}
                for call in (*message.tool_calls, *message.invalid_tool_calls)
            ]
        elif isinstance(message, ToolMessage):
            outputs.append({"call_id": message.tool_call_id, "content": message.content})
    return {"tool_calls": calls, "tool_outputs": outputs}
