"""Record what your agent does, from inside the agent, without changing what it does."""

from __future__ import annotations

import dataclasses
import json
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date, datetime, time
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Any, TypeVar
from uuid import UUID

from hollowtrace.contextloss.check import check_events
from hollowtrace.contextloss.policy import ContextPolicy
from hollowtrace.contextloss.trace import Event, Kind, write_trace
from hollowtrace.report import Report

T = TypeVar("T")

DEFAULT_TRACE = "default"

# Endpoints that share a body shape with model requests but do not produce an answer.
_NOT_MODEL_REQUESTS = (
    "/count_tokens",
    "/input_tokens",
    "/embeddings",
    "/moderations",
    "/api/embed",
    "/count-tokens",
    "/cachedContents",
    ":countTokens",
    ":computeTokens",
)
_MODEL_REQUEST_KEYS = ("messages", "input", "contents")


class ContextRecorder:
    """Collects tool results and outgoing requests, then compares them.

    Recording never raises and never alters what passes through. If a value cannot be
    captured, the check later reports an incomplete run instead of a pass.
    """

    def __init__(self, *, to_json: Callable[[Any], Any] | None = None) -> None:
        self._events: list[Event] = []
        self._lock = threading.Lock()
        self._to_json = to_json
        self._trace: ContextVar[str] = ContextVar("hollowtrace_trace", default=DEFAULT_TRACE)

    @contextmanager
    def trace(self, trace_id: str) -> Iterator[ContextRecorder]:
        """Attribute everything recorded inside the block to one conversation.

        Works across ``await`` and in ``asyncio`` tasks started inside the block. Worker
        threads do not inherit it, so pass ``trace_id=`` explicitly there.
        """
        token = self._trace.set(trace_id)
        try:
            yield self
        finally:
            self._trace.reset(token)

    def tool_result(
        self, call_id: str, result: T, *, tool: str = "tool", trace_id: str | None = None
    ) -> T:
        """Snapshot a raw tool result and return it unchanged. Call this first."""
        self._add("tool_result", result, call_id=call_id, tool=tool, trace_id=trace_id)
        return result

    def stage(self, name: str, call_id: str, value: T, *, trace_id: str | None = None) -> T:
        """Snapshot a tool result part-way through your pipeline and return it unchanged.

        Optional. Each stage narrows down where something disappeared.
        """
        self._add("stage", value, call_id=call_id, stage=name, trace_id=trace_id)
        return value

    def call_failed(self, call_id: str, *, tool: str = "tool", trace_id: str | None = None) -> None:
        """Record that a tool call ended in an error, so nothing was delivered for it."""
        self._append(Event("call_failed", self._trace_id(trace_id), call_id=call_id, tool=tool))

    def request(self, body: Any, *, trace_id: str | None = None) -> None:
        """Snapshot an outgoing model request: the parsed body, or its JSON text or bytes."""
        if isinstance(body, bytes | bytearray | str):
            try:
                body = json.loads(body)
            except (ValueError, RecursionError):
                self._append(
                    Event(
                        "request",
                        self._trace_id(trace_id),
                        unavailable="the captured request body is not complete JSON",
                    )
                )
                return
        self._add("request", body, trace_id=trace_id)

    def on_http_request(self, request: Any) -> None:
        """Request hook for ``httpx`` and ``httpx2`` clients, which model SDKs build on.

        Pass it as ``event_hooks={"request": [recorder.on_http_request]}``. It sees the exact
        bytes the SDK is about to send. Requests that are not model requests are ignored.
        """
        try:
            path = str(request.url.path).rstrip("/")
            if request.method != "POST" or path.endswith(_NOT_MODEL_REQUESTS):
                return
            body = request.read()
        except Exception as error:  # a broken recorder must not break the agent
            self._append(Event("request", self._trace_id(None), unavailable=_reading_failed(error)))
            return
        self._http_body(body)

    async def on_async_http_request(self, request: Any) -> None:
        """The same hook for ``AsyncClient``."""
        try:
            path = str(request.url.path).rstrip("/")
            if request.method != "POST" or path.endswith(_NOT_MODEL_REQUESTS):
                return
            body = await request.aread()
        except Exception as error:
            self._append(Event("request", self._trace_id(None), unavailable=_reading_failed(error)))
            return
        self._http_body(body)

    def on_aws_request(self, request: Any, **_: Any) -> None:
        """Handler for ``boto3``, which does not use ``httpx``. It sees the bytes to be sent.

        ``client.meta.events.register("before-send.bedrock-runtime", recorder.on_aws_request)``
        """
        try:
            path = str(request.url).partition("?")[0].rstrip("/")
            body = request.body
        except Exception as error:  # a broken recorder must not break the agent
            self._append(Event("request", self._trace_id(None), unavailable=_reading_failed(error)))
            return
        if request.method == "POST" and not path.endswith(_NOT_MODEL_REQUESTS):
            self._http_body(body)

    def _http_body(self, body: Any) -> None:
        try:
            parsed = json.loads(body)
        except (ValueError, TypeError, RecursionError):
            return
        if isinstance(parsed, dict) and any(key in parsed for key in _MODEL_REQUEST_KEYS):
            self.request(parsed)

    @property
    def in_trace(self) -> bool:
        """Whether a :meth:`trace` block is open here."""
        return self._trace.get() != DEFAULT_TRACE

    @property
    def events(self) -> tuple[Event, ...]:
        with self._lock:
            return tuple(self._events)

    def check(self, policy: ContextPolicy | None = None, *, target: str = "recorder") -> Report:
        """Compare every recorded result with the requests that followed it."""
        return check_events(self.events, policy, target=target)

    def save(self, path: str | Path, *, include_raw_values: bool = False) -> Path:
        """Write the trace to disk for ``hollowtrace contextloss FILE``.

        A trace holds complete tool results and prompts, so this refuses to run unless you
        pass ``include_raw_values=True``.
        """
        if not include_raw_values:
            raise ValueError(
                "a saved trace contains raw tool results and prompts; "
                "pass include_raw_values=True to write it anyway"
            )
        target = Path(path)
        write_trace(self.events, target)
        return target

    def _trace_id(self, explicit: str | None) -> str:
        return self._trace.get() if explicit is None else explicit

    def _add(
        self,
        kind: Kind,
        value: Any,
        *,
        trace_id: str | None,
        call_id: str | None = None,
        tool: str | None = None,
        stage: str | None = None,
    ) -> None:
        payload = reason = None
        try:
            payload = json.dumps(value, default=self._default)
        except Exception as error:  # reported later as an unavailable capture
            reason = f"the value could not be converted to JSON ({type(error).__name__})"
        self._append(
            Event(
                kind,
                self._trace_id(trace_id),
                call_id=call_id,
                tool=tool,
                stage=stage,
                payload=payload,
                unavailable=reason,
            )
        )

    def _append(self, event: Event) -> None:
        with self._lock:
            self._events.append(event)

    def _default(self, value: Any) -> Any:
        if self._to_json is not None:
            return self._to_json(value)
        return to_jsonable(value)


def to_jsonable(value: Any) -> Any:
    """Convert common Python values that ``json`` does not handle on its own."""
    if hasattr(value, "model_dump"):  # Pydantic
        return value.model_dump(mode="json")
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
    if isinstance(value, datetime | date | time):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, UUID | Decimal | Path):
        return str(value)
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, set | frozenset):
        return sorted(value, key=repr)
    raise TypeError(type(value).__name__)


def _reading_failed(error: Exception) -> str:
    return f"the HTTP request body could not be read ({type(error).__name__})"
