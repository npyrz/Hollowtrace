"""The headline case: a query returns 100 orders and the model request carries 40."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from typing import Any

from hollowtrace import ContextPolicy, ContextRecorder


def query_orders() -> dict[str, Any]:
    """Return 100 orders from a real local query. Only order 87 needs review."""
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE orders (order_id INTEGER, total REAL, needs_review INTEGER)")
        db.executemany(
            "INSERT INTO orders VALUES (?, ?, ?)",
            [(n, n * 1.5, int(n == 87)) for n in range(1, 101)],
        )
        rows = db.execute("SELECT * FROM orders ORDER BY order_id").fetchall()
    return {"orders": [{"order_id": i, "total": t, "needs_review": bool(r)} for i, t, r in rows]}


def chat_request(call_id: str, content: str, tool: str = "list_orders") -> dict[str, Any]:
    return {
        "model": "example",
        "messages": [
            {"role": "user", "content": "Which orders need review?"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": tool, "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": call_id, "content": content},
        ],
    }


def test_forwarding_40_of_100_orders_reports_exactly_60_missing_including_87() -> None:
    recorder = ContextRecorder()
    result = recorder.tool_result("call_1", query_orders(), tool="list_orders")
    limited = {"orders": result["orders"][:40]}
    recorder.stage("limit_rows", "call_1", limited)
    recorder.request(chat_request("call_1", json.dumps(limited)))

    report = recorder.check(ContextPolicy(keys={"orders": "order_id"}))

    assert report.exit_code == 1
    assert not report.errors
    [finding] = report.findings
    assert finding.code == "missing-record"
    assert finding.count == 60
    assert finding.where["path"] == "$.orders[*]"
    assert finding.where["tool"] == "list_orders"
    assert finding.where["call_id"] == "call_1"
    assert [i.key for i in finding.instances] == [{"order_id": n} for n in range(41, 101)]
    assert {"order_id": 87} in [i.key for i in finding.instances]
    assert finding.where["transition"] == {
        "last_intact": "tool result",
        "first_changed": "stage limit_rows",
        "stages_observed": 1,
    }


def test_endpoints_only_does_not_blame_a_component() -> None:
    recorder = ContextRecorder()
    result = recorder.tool_result("call_1", query_orders(), tool="list_orders")
    recorder.request(chat_request("call_1", json.dumps({"orders": result["orders"][:40]})))

    [finding] = recorder.check().findings
    assert finding.count == 60
    assert finding.where["transition"] == {
        "last_intact": "tool result",
        "first_changed": "request 1",
        "stages_observed": 0,
    }


def test_reordered_intact_orders_pass() -> None:
    recorder = ContextRecorder()
    result = recorder.tool_result("call_1", query_orders(), tool="list_orders")
    recorder.request(chat_request("call_1", json.dumps({"orders": result["orders"][::-1]})))

    report = recorder.check(ContextPolicy(keys={"orders": "order_id"}))
    assert (report.status, report.exit_code) == ("clean", 0)
    assert [note.code for note in report.notes] == ["reordered"]


def test_mutating_the_result_after_capture_does_not_hide_the_loss() -> None:
    recorder = ContextRecorder()
    result = recorder.tool_result("call_1", query_orders(), tool="list_orders")
    del result["orders"][40:]  # in-place truncation of the very object that was captured
    recorder.request(chat_request("call_1", json.dumps(result)))

    assert recorder.check().findings[0].count == 60


def test_no_request_is_incomplete_not_clean() -> None:
    recorder = ContextRecorder()
    recorder.tool_result("call_1", query_orders(), tool="list_orders")
    report = recorder.check()
    assert (report.status, report.exit_code) == ("incomplete", 2)
    assert "not-delivered" in [error.code for error in report.errors]


def test_default_report_hides_record_keys_until_asked() -> None:
    recorder = ContextRecorder()
    result = recorder.tool_result("call_1", query_orders(), tool="list_orders")
    recorder.request(chat_request("call_1", json.dumps({"orders": result["orders"][:86]})))
    report = recorder.check()

    hidden = report.to_dict()["findings"][0]["instances"][0]
    shown = report.to_dict(show_keys=True)["findings"][0]["instances"][0]
    assert hidden == {"path": "$.orders[86]"}
    assert shown == {"path": "$.orders[86]", "key": {"order_id": 87}}
