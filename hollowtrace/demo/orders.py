"""A small order-support agent. Its middleware keeps the first rows and drops the rest."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from typing import Any

from hollowtrace.contextloss import ContextRecorder

CALL_ID = "call_1"
TOOL = "list_orders"
ROW_LIMIT = 40


def list_orders() -> dict[str, Any]:
    """The tool: a real query over 100 synthetic orders. One of them needs review."""
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE orders (order_id INTEGER PRIMARY KEY, status TEXT)")
        db.executemany(
            "INSERT INTO orders VALUES (?, ?)",
            [(n, "needs_review" if n == 87 else "shipped") for n in range(1, 101)],
        )
        rows = db.execute("SELECT order_id, status FROM orders ORDER BY order_id").fetchall()
    return {"orders": [{"order_id": order_id, "status": status} for order_id, status in rows]}


def limit_rows(result: dict[str, Any]) -> dict[str, Any]:
    """The bug: a "sensible" limit with no sign that anything was removed."""
    return {"orders": result["orders"][:ROW_LIMIT]}


def build_request(result: dict[str, Any]) -> dict[str, Any]:
    """The request body an agent framework would send next."""
    call = {"id": CALL_ID, "type": "function", "function": {"name": TOOL, "arguments": "{}"}}
    return {
        "model": "any-model",
        "messages": [
            {"role": "user", "content": "Which orders need review?"},
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": CALL_ID, "content": json.dumps(result)},
        ],
    }


def run_agent(recorder: ContextRecorder, *, limited: bool) -> dict[str, Any]:
    """One turn of the agent, up to the request it would send. Returns that request."""
    result = recorder.tool_result(CALL_ID, list_orders(), tool=TOOL)
    if limited:
        result = recorder.stage("limit_rows", CALL_ID, limit_rows(result))
    request = build_request(result)
    recorder.request(request)
    return request


def orders_needing_review(request: dict[str, Any]) -> list[int]:
    """The best possible answer from a request. A model cannot know more than this."""
    content = json.loads(request["messages"][-1]["content"])
    return [o["order_id"] for o in content["orders"] if o["status"] == "needs_review"]
