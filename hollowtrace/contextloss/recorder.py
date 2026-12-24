"""Record what your agent does, from inside the agent, without changing what it does."""

from __future__ import annotations

import dataclasses
import functools
import inspect
import json
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date, datetime, time
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Any, ParamSpec, TypeVar, overload
from uuid import UUID

from hollowtrace.contextloss.check import check_events
from hollowtrace.contextloss.policy import ContextPolicy
from hollowtrace.contextloss.trace import Event, Kind, write_trace
from hollowtrace.report import Report

T = TypeVar("T")
P = ParamSpec("P")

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

    @overload
    def tool(self, function: Callable[P, T], /) -> Callable[P, T]: ...

    @overload
    def tool(self, /, *, name: str) -> Callable[[Callable[P, T]], Callable[P, T]]: ...

    def tool(self, function: Any = None, /, *, name: str | None = None) -> Any:
        """Record every result of a function, sync or ``async``, without its call ID.

        Use it as ``@recorder.tool``, or wrap an existing function with ``recorder.tool(fn)``.
        The check finds the call by its name and arguments in the requests that follow. Pass
        ``name`` if the model knows the tool by another name than the function has.
        """
        if function is None:
            return functools.partial(self._wrap, name=name)
        return self._wrap(function, name=name)

    def _wrap(self, function: Callable[..., Any], *, name: str | None) -> Callable[..., Any]:
        tool = name or getattr(function, "__name__", "tool")

        async def finish(result: Any, arguments: dict[str, Any], trace_id: str) -> Any:
            try:
                result = await result
            except BaseException:
                self._add_run(tool, {**arguments, "failed": True}, trace_id)
                raise
            self._add_run(tool, {**arguments, "result": result}, trace_id)
            return result

        @functools.wraps(function)
        def run(*args: Any, **kwargs: Any) -> Any:
            arguments = self._arguments(function, args, kwargs)
            trace_id = self._trace_id(None)
            try:
                result = function(*args, **kwargs)
            except BaseException:
                self._add_run(tool, {**arguments, "failed": True}, trace_id)
                raise
            if inspect.isawaitable(result):
                return finish(result, arguments, trace_id)
            self._add_run(tool, {**arguments, "result": result}, trace_id)
            return result

        if inspect.iscoroutinefunction(function):
            # Frameworks look at the function to decide whether to await it.
            @functools.wraps(function)
            async def run_async(*args: Any, **kwargs: Any) -> Any:
                return await run(*args, **kwargs)

            return run_async
        return run

    def _arguments(
        self, function: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> dict[str, Any]:
        """Copy the arguments by name, before the function can change them.

        Also says which ones could not be copied, and which defaults the function will use, so
        that the check never takes such an argument for a lost one.
        """
        defaults: dict[str, Any] = {}
        unrecorded: list[str] | None = []
        try:
            signature = inspect.signature(function)
            bound = signature.bind(*args, **kwargs)
            named = dict(bound.arguments)
            for parameter in signature.parameters.values():
                if parameter.kind is parameter.VAR_KEYWORD:
                    named |= named.pop(parameter.name, {})
                elif parameter.kind is parameter.VAR_POSITIONAL:
                    if named.get(parameter.name):
                        unrecorded = None  # these values have no names
                elif parameter.name not in named and parameter.default is not parameter.empty:
                    defaults[parameter.name] = parameter.default
        except (TypeError, ValueError):
            named = dict(kwargs)
            if args:
                unrecorded = None
        copied, failed = self._copy(named)
        return {
            "arguments": copied,
            "defaults": self._copy(defaults)[0],
            "unrecorded": None if unrecorded is None else failed,
        }

    def _copy(self, values: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        """The values as JSON, and the names of those that are none, such as a session."""
        copied, failed = {}, []
        for name, value in values.items():
            try:
                copied[name] = json.loads(json.dumps(value, default=self._default))
            except Exception:
                failed.append(name)
        return copied, failed

    def _add_run(self, tool: str, run: dict[str, Any], trace_id: str) -> None:
        self._add("tool_run", run, tool=tool, trace_id=trace_id)

    def reply(self, body: T, *, trace_id: str | None = None) -> T:
        """Record a model's reply and return it unchanged. Rarely needed.

        ``tool`` reads the call IDs from the next request. If the provider keeps the history,
        as with ``previous_response_id``, that request does not have them, and the reply does.
        For a streamed reply, pass the final response that the SDK assembles.
        """
        self._add("reply", body, trace_id=trace_id)
        return body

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
            if request.method != "POST" or path.endswith(_NOT_MODEL_REQUESTS):
                return
            body = request.body
        except Exception as error:  # a broken recorder must not break the agent
            self._append(Event("request", self._trace_id(None), unavailable=_reading_failed(error)))
            return
        self._http_body(body)

    def _http_body(self, body: Any) -> None:
        try:
            parsed = json.loads(body)
        except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
            return  # not JSON, so not a model request
        except (ValueError, RecursionError) as error:
            # JSON beyond Python's limits. It may be a model request, so it must not go unnoticed.
            self._append(Event("request", self._trace_id(None), unavailable=_reading_failed(error)))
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
