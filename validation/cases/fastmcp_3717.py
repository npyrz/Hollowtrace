"""FastMCP issue #3717: a response over the size limit breaks tools that have an output schema.

In the affected version the server rejects its own result. In the fixed version it sends text
that was cut in the middle. A client that validates output schemas still refuses that text, and
one that does not validate passes it on with required fields gone. Hollowtrace has to tell a
failed call from a damaged delivery.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

from harness import FIXTURES, Case, fixture, main

from hollowtrace import ContextRecorder, Report

FIXTURE = "fastmcp_3717.json"
LIMIT, RAISED_LIMIT = 2_000, 20_000
SMALL, LARGE = 5, 100
CALL = "call_1"
TOOL = "list_orders"


def order_report(size: int) -> dict[str, Any]:
    """A typed result whose most important fields come last."""
    return {
        "region": "north",
        "orders": [{"order_id": n, "status": "paid"} for n in range(1, size + 1)],
        "total": size,
        "needs_review": [size],
    }


def call_live_server() -> dict[str, Any]:
    """Call the tool through the installed FastMCP version, then again with a higher limit."""
    import asyncio

    import fastmcp_server

    return {
        name: asyncio.run(fastmcp_server.call(TOOL, order_report(size), limit))
        for name, size, limit in (
            ("below", SMALL, LIMIT),
            ("above", LARGE, LIMIT),
            ("raised", LARGE, RAISED_LIMIT),
        )
    }


def check(size: int, observed: dict[str, Any], client: str) -> Report:
    """Feed one observed call to Hollowtrace the way an agent with this client would."""
    recorder = ContextRecorder()
    recorder.tool_result(CALL, order_report(size), tool=TOOL)
    recorder.stage("response limiter", CALL, observed["middleware_text"])
    received = observed[client]
    if received["error"]:
        recorder.call_failed(CALL, tool=TOOL)
    requested = {"name": TOOL, "arguments": "{}"}
    recorder.request(
        {
            "model": "scripted",
            "messages": [
                {"role": "user", "content": "Which orders need review?"},
                {
                    "role": "assistant",
                    "tool_calls": [{"id": CALL, "type": "function", "function": requested}],
                },
                {
                    "role": "tool",
                    "tool_call_id": CALL,
                    "content": received["text"] or "The tool call failed.",
                },
            ],
        }
    )
    return recorder.check()


CLIENTS = {
    "validating_client": "client that validates",
    "plain_client": "client that does not validate",
}

# What each client gets above the limit. An error means nothing was delivered.
ERRORS = {
    ("affected", "validating_client"): "server: no structured result",
    ("affected", "plain_client"): "server: no structured result",
    ("patched", "validating_client"): "client: no structured result",
    ("patched", "plain_client"): None,
}


def run(case: Case) -> None:
    """Call a typed tool below and above the response limit, then check what was delivered."""
    assert case.variant is not None
    frozen = fixture(FIXTURE)[case.variant]
    if case.live:
        observed = call_live_server()
        case.equal("Matches the frozen recording", "observation", observed == frozen, True)
    else:
        observed = frozen
    below, above, raised = observed["below"], observed["above"], observed["raised"]

    for client, label in CLIENTS.items():
        case.equal(
            f"Below the limit, {label}: receives everything",
            "control",
            json.loads(below[client]["text"]),
            order_report(SMALL),
        )
        case.report(
            f"Below the limit, {label}: check",
            "control",
            check(SMALL, below, client),
            status="clean",
        )

    case.equal(
        "Above the limit: the limiter dropped the structured result",
        "observation",
        above["middleware_kept_structure"],
        False,
    )
    for client, label in CLIENTS.items():
        expected = ERRORS[case.variant, client]
        case.equal(f"Above the limit, {label}: error", "fault", above[client]["error"], expected)
        report = check(LARGE, above, client)
        if expected:
            _failed_call_is_no_delivery(case, label, report)
        else:
            _cut_text_is_a_loss(case, label, report, above[client]["text"])
    for client, label in CLIENTS.items():
        case.report(
            f"Same call with a higher limit, {label}: check",
            "corrected",
            check(LARGE, raised, client),
            status="clean",
        )
    case.numbers |= {
        "limit_bytes": LIMIT,
        "errors": {client: above[client]["error"] for client in CLIENTS},
    }


def _failed_call_is_no_delivery(case: Case, label: str, report: Report) -> None:
    case.report(
        f"Above the limit, {label}: check",
        "fault",
        report,
        status="incomplete",
        errors=[f"call-failed: {TOOL} {CALL}"],
    )
    case.equal(
        f"Above the limit, {label}: comparisons with a model request",
        "fault",
        report.details["comparisons"],
        0,
    )


def _cut_text_is_a_loss(case: Case, label: str, report: Report, text: str) -> None:
    # Counted without Hollowtrace: the complete order objects left in the cut text.
    whole = [int(n) for n in re.findall(r'\{"order_id":(\d+),"status":"paid"\}', text)]
    lost = LARGE - len(whole)
    case.report(
        f"Above the limit, {label}: check",
        "fault",
        report,
        status="violation",
        findings=[
            f"broken-json: {TOOL} {CALL} $ x1 in request 1",
            f"missing-record: {TOOL} {CALL} $.orders[*] x{lost} in request 1",
            f"missing-field: {TOOL} {CALL} $.total x1 in request 1",
            f"missing-field: {TOOL} {CALL} $.needs_review x1 in request 1",
        ],
    )
    case.equal(
        f"Above the limit, {label}: loss first seen at",
        "fault",
        sorted({f.where["transition"]["first_changed"] for f in report.findings}),
        ["stage response limiter"],
    )
    case.numbers |= {"orders": LARGE, "orders_lost": lost, "last_whole_order": whole[-1]}


def freeze(_: Path, variant: str | None) -> dict[str, Any]:
    """Record one version. The other version's recording stays as it is."""
    assert variant is not None
    path = FIXTURES / FIXTURE
    recorded = fixture(FIXTURE) if path.exists() else {}
    return {**recorded, variant: call_live_server()}


if __name__ == "__main__":
    sys.exit(
        main(
            run,
            case_id="fastmcp-3717",
            packages=("fastmcp", "mcp", "pydantic"),
            freeze=(FIXTURE, freeze),
        )
    )
