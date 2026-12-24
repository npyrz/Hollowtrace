"""Real LangChain and LangGraph agents, with a model that answers offline."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Annotated, Any
from uuid import uuid4

import pytest

from hollowtrace import ContextPolicy, ContextRecorder
from tests.helpers import codes

pytest.importorskip("langchain", reason="the integration tests need the dev extra")
pytest.importorskip("langchain_openai")
httpx = pytest.importorskip("httpx2")

from langchain.agents import create_agent  # noqa: E402
from langchain.agents.middleware import (  # noqa: E402
    ClearToolUsesEdit,
    ContextEditingMiddleware,
    wrap_tool_call,
)
from langchain_core.messages import AIMessage, ToolMessage  # noqa: E402
from langchain_core.tools import InjectedToolCallId, StructuredTool, tool  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.types import Command  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from hollowtrace.langchain import ContextCallback  # noqa: E402

ORDERS = [{"order_id": n, "needs_review": n == 87} for n in range(1, 101)]


@tool
def list_orders(region: str) -> list[dict[str, Any]]:
    """List the orders of a region."""
    return ORDERS


def _reply(request: Any) -> Any:
    """Ask for two parallel calls after each question, then finish. Streams if asked to."""
    body = json.loads(request.read())
    asked = body["messages"][-1]["role"] == "user"
    turn = sum(m["role"] == "user" for m in body["messages"])
    calls = [
        {
            "index": n,
            "id": f"call_{turn}_{region}",
            "type": "function",
            "function": {"name": body["tools"][0]["function"]["name"], "arguments": arguments},
        }
        for n, region in enumerate(("east", "west"))
        for arguments in [json.dumps({"region": region})]
    ]
    message = (
        {"role": "assistant", "content": None, "tool_calls": calls}
        if asked
        else {
            "role": "assistant",
            "content": "done",
        }
    )
    finish = "tool_calls" if asked else "stop"
    base = {"id": "1", "created": 0, "model": "offline"}
    if not body.get("stream"):
        choice = {"index": 0, "message": message, "finish_reason": finish}
        return httpx.Response(200, json={**base, "object": "chat.completion", "choices": [choice]})
    deltas: list[dict[str, Any]] = [message]
    if asked:  # arguments arrive in pieces, as they do from the real API
        opened = [{**c, "function": {**c["function"], "arguments": ""}} for c in calls]
        pieces = [
            {"index": c["index"], "function": {"arguments": part}}
            for c in calls
            for part in (c["function"]["arguments"][:5], c["function"]["arguments"][5:])
        ]
        deltas = [{**message, "tool_calls": opened}, *({"tool_calls": [p]} for p in pieces)]
    choices = [{"index": 0, "delta": delta, "finish_reason": None} for delta in deltas]
    choices.append({"index": 0, "delta": {}, "finish_reason": finish})
    events = [{**base, "object": "chat.completion.chunk", "choices": [c]} for c in choices]
    text = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
    return httpx.Response(200, text=text, headers={"content-type": "text/event-stream"})


def _model(**options: Any) -> ChatOpenAI:
    hooks = options.pop("event_hooks", {})
    transport = httpx.MockTransport(_reply)
    return ChatOpenAI(
        model="offline",
        api_key="offline",
        http_client=httpx.Client(transport=transport, event_hooks=hooks),
        http_async_client=httpx.AsyncClient(transport=transport),
        **options,
    )


@wrap_tool_call
def cut_west(request: Any, handler: Callable[[Any], Any]) -> Any:
    """A size limit, as applications add it, but only for one of the two calls."""
    message = handler(request)
    if request.tool_call["args"]["region"] == "west":
        message.content = message.content[:900]
    return message


def _ask(agent: Any, config: dict[str, Any], mode: str) -> None:
    question = {"messages": [("user", "Which orders need review?")]}
    if mode == "invoke":
        agent.invoke(question, config)
    elif mode == "stream":
        assert list(agent.stream(question, config, stream_mode="messages"))
    else:

        async def run() -> None:
            async for _ in agent.astream(question, config, stream_mode="messages"):
                pass

        asyncio.run(run())


@pytest.mark.parametrize("mode", ["invoke", "stream", "astream"])
def test_an_intact_agent_is_clean(mode: str) -> None:
    recorder = ContextRecorder()
    agent = create_agent(_model(streaming=mode != "invoke"), [list_orders])
    _ask(agent, {"callbacks": [ContextCallback(recorder)]}, mode)
    report = recorder.check()
    assert (report.status, report.notes, report.details["comparisons"]) == ("clean", (), 2)


@pytest.mark.parametrize("mode", ["invoke", "stream"])
def test_what_middleware_cuts_is_found_in_the_right_call(mode: str) -> None:
    recorder = ContextRecorder()
    agent = create_agent(_model(streaming=mode != "invoke"), [list_orders], middleware=[cut_west])
    _ask(agent, {"callbacks": [ContextCallback(recorder)]}, mode)
    report = recorder.check()
    assert codes(report) == [("broken-json", "$", 1), ("missing-record", "$[*]", 78)]
    assert {(f.where["tool"], f.where["call_id"]) for f in report.findings} == {
        ("list_orders", "call_1_west")
    }
    assert not report.errors


def test_results_cleared_from_a_later_turn_are_found() -> None:
    recorder = ContextRecorder()
    editing = ContextEditingMiddleware(edits=[ClearToolUsesEdit(trigger=100, keep=2)])
    agent = create_agent(
        _model(), [list_orders], middleware=[editing], checkpointer=InMemorySaver()
    )
    config = {
        "callbacks": [ContextCallback(recorder)],
        "configurable": {"thread_id": "customer-1"},
    }
    _ask(agent, config, "invoke")
    assert recorder.check().ok
    _ask(agent, config, "invoke")
    report = recorder.check()
    assert {f.where["call_id"] for f in report.findings} == {"call_1_east", "call_1_west"}
    assert {f.where["trace_id"] for f in report.findings} == {"customer-1"}
    assert recorder.check(ContextPolicy(history="first")).ok


def test_threads_are_told_apart_although_their_call_ids_are_equal() -> None:
    recorder = ContextRecorder()
    for thread, middleware in (("good", []), ("bad", [cut_west])):
        agent = create_agent(_model(), [list_orders], middleware=middleware)
        config = {
            "callbacks": [ContextCallback(recorder)],
            "configurable": {"thread_id": thread},
        }
        _ask(agent, config, "invoke")
    report = recorder.check()
    assert {f.where["trace_id"] for f in report.findings} == {"bad"}
    assert not report.errors


def test_an_open_trace_block_takes_precedence() -> None:
    recorder = ContextRecorder()
    config = {"callbacks": [ContextCallback(recorder)], "configurable": {"thread_id": "t"}}
    with recorder.trace("mine"):
        _ask(create_agent(_model(), [list_orders]), config, "invoke")
    assert {event.trace_id for event in recorder.events} == {"mine"}
    assert recorder.check().ok


def test_the_http_hook_can_see_the_requests_instead() -> None:
    recorder = ContextRecorder()
    model = _model(event_hooks={"request": [recorder.on_http_request]})
    config = {
        "callbacks": [ContextCallback(recorder, requests=False)],
        "configurable": {"thread_id": "t"},
    }
    _ask(create_agent(model, [list_orders]), config, "invoke")
    assert recorder.events[-1].value()["model"] == "offline"
    report = recorder.check()
    assert (report.status, report.details["comparisons"]) == ("clean", 2)


def test_a_tool_that_raises_is_a_failed_call() -> None:
    @tool
    def list_orders(region: str) -> list[int]:
        """List the orders of a region."""
        if region == "west":
            raise ValueError("secret-value")
        return [1, 2, 3]

    @wrap_tool_call
    def explain(request: Any, handler: Callable[[Any], Any]) -> Any:
        try:
            return handler(request)
        except ValueError:
            return ToolMessage("Try again later", tool_call_id=request.tool_call["id"])

    recorder = ContextRecorder()
    agent = create_agent(_model(), [list_orders], middleware=[explain])
    _ask(agent, {"callbacks": [ContextCallback(recorder)]}, "invoke")
    report = recorder.check()
    assert report.ok
    assert {c["call_id"]: c["status"] for c in report.details["calls"]} == {
        "call_1_east": "intact",
        "call_1_west": "failed",
    }


def test_a_tool_that_updates_the_graph_itself() -> None:
    @tool
    def list_orders(region: str, tool_call_id: Annotated[str, InjectedToolCallId]) -> Any:
        """List the orders of a region."""
        answer = ToolMessage(json.dumps(ORDERS), tool_call_id=tool_call_id)
        return Command(update={"messages": [answer]})

    recorder = ContextRecorder()
    agent = create_agent(_model(), [list_orders])
    _ask(agent, {"callbacks": [ContextCallback(recorder)]}, "invoke")
    assert (recorder.check().status, recorder.check().details["comparisons"]) == ("clean", 2)


def test_content_blocks_are_compared_by_their_text() -> None:
    @tool
    def list_orders(region: str) -> list[dict[str, str]]:
        """List the orders of a region."""
        return [{"type": "text", "text": json.dumps(row)} for row in ORDERS[:3]]

    recorder = ContextRecorder()
    agent = create_agent(_model(), [list_orders])
    _ask(agent, {"callbacks": [ContextCallback(recorder)]}, "invoke")
    assert (recorder.check().status, recorder.check().details["comparisons"]) == ("clean", 2)


def test_a_wrapped_function_under_a_langchain_tool_shows_what_the_tool_itself_dropped() -> None:
    recorder = ContextRecorder()
    fetch = recorder.tool(name="list_orders")(lambda region: ORDERS)

    @tool
    def list_orders(region: str) -> list[dict[str, Any]]:
        """List the orders of a region."""
        return fetch(region)[:40]

    agent = create_agent(_model(), [list_orders])
    _ask(agent, {"callbacks": [ContextCallback(recorder)]}, "invoke")
    report = recorder.check()
    assert codes(report) == [("missing-record", "$[*]", 60)] * 2
    assert not report.errors
    steps = {f.where["transition"]["first_changed"] for f in report.findings}
    assert steps == {"stage recorded result"}


def test_an_argument_that_the_schema_does_not_know_is_lost() -> None:
    """LangChain validates the arguments with the schema and drops the others without an error."""

    class Schema(BaseModel):
        order: int

    recorder = ContextRecorder()

    @recorder.tool
    def refund(order: int, amount: float | None = None) -> str:
        return "refunded"

    lossy = StructuredTool.from_function(refund, description="Refund", args_schema=Schema)
    call = {"name": "refund", "args": {"order": 87, "amount": 50}, "id": "c1", "type": "tool_call"}
    answer = lossy.invoke(call)
    history = [AIMessage("", tool_calls=[call]), answer]
    ContextCallback(recorder).on_chat_model_start(None, [history], run_id=uuid4())
    report = recorder.check()
    assert [(f.code, f.where["path"]) for f in report.findings] == [
        ("missing-argument", "$.amount")
    ]
    assert not report.errors
