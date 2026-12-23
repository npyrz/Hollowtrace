"""ContextLoss on 100 real Chicago 311 service requests.

The rows are real. The request IDs are synthetic, the agent is local and the losses are ours.
"""

from __future__ import annotations

import sqlite3
import sys
from collections import Counter
from collections.abc import Iterable
from contextlib import closing
from typing import Any

from agent import Call, Conversation, View, converse
from harness import Case, fixture, hidden_loss, main, places

from hollowtrace import ContextPolicy, Report

QUESTION = "How many of these service requests are open, completed or canceled?"
POLICY = ContextPolicy(keys={"requests": "row"})  # not the request ID, which one run removes

LOST_STATUS = (12, 47, 88)
LOST_ID = (7, 63)


def service_requests() -> dict[str, Any]:
    """The frozen rows with an independent row number and a synthetic request ID."""
    rows = fixture("chicago_311.json")["rows"]
    return {
        "requests": [
            {"row": n, "request_id": f"REQ-{n:03d}", "type": kind, "status": status}
            for n, (kind, status) in enumerate(rows, start=1)
        ]
    }


def summarize_by_status() -> Any:
    """The scripted model: fetch the requests, then count what the request body shows."""
    view: View = yield [Call("call_1", "fetch_requests")]
    counts = Counter(r["status"] for r in view.result("call_1")["requests"] if "status" in r)
    yield ", ".join(f"{status}: {count}" for status, count in sorted(counts.items()))


def ask(*, without: str | None = None, rows: Iterable[int] = ()) -> Conversation:
    """One conversation, optionally with middleware that drops a field from some rows."""
    affected = set(rows)

    def forward(_: Call, result: Any) -> Any:
        for row in result["requests"]:
            if row["row"] in affected:
                del row[without]
        return result

    return converse(
        summarize_by_status(), [QUESTION], lambda *_: service_requests(), forward=forward
    )


def run(case: Case) -> None:
    """Count service requests by status, with and without lost fields."""
    data = fixture("chicago_311.json")
    totals = data["totals_by_status"]
    correct = ", ".join(f"{status}: {count}" for status, count in sorted(totals.items()))
    requests = service_requests()["requests"]

    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE requests (status TEXT)")
        db.executemany("INSERT INTO requests VALUES (?)", [(r["status"],) for r in requests])
        counted = dict(db.execute("SELECT status, count(*) FROM requests GROUP BY status"))
    case.equal("Rows, counted here in SQL and by the city's server", "observation", counted, totals)

    clean = ask()
    case.equal("Summary with everything delivered", "control", clean.answers, [correct])
    case.report(
        "All 100 requests delivered", "control", clean.recorder.check(POLICY), status="clean"
    )

    lost = ask(without="status", rows=LOST_STATUS)
    report = lost.recorder.check(POLICY)
    case.report(
        "Status removed from 3 requests",
        "fault",
        report,
        status="violation",
        findings=["missing-field: fetch_requests call_1 $.requests[*].status x3 in request 2"],
    )
    case.equal(
        "Exact places of the 3 lost statuses",
        "fault",
        places(report),
        [f"$.requests[{row - 1}].status row={row}" for row in LOST_STATUS],
    )
    lost_statuses = _rows(report)
    case.equal("Summary is now wrong", "observation", lost.answers[0] == correct, False)

    renamed = ask(without="request_id", rows=LOST_ID)
    report = renamed.recorder.check(POLICY)
    case.report(
        "Request ID removed from 2 requests",
        "fault",
        report,
        status="violation",
        findings=["missing-field: fetch_requests call_1 $.requests[*].request_id x2 in request 2"],
    )
    case.equal(
        "Exact places of the 2 lost IDs",
        "fault",
        places(report),
        [f"$.requests[{row - 1}].request_id row={row}" for row in LOST_ID],
    )
    case.equal("Summary still looks correct", "observation", renamed.answers, [correct])

    case.report("Middleware corrected", "corrected", ask().recorder.check(POLICY), status="clean")
    case.numbers = {
        "records": len(requests),
        "statuses": totals,
        "wrong_summary": lost.answers[0],
        "correct_summary": correct,
        "rows_without_status": lost_statuses,
        "rows_without_id": _rows(report),
        "outcomes": [
            hidden_loss("`status` of 3 requests", "Summary", lost.answers == [correct]),
            hidden_loss("`request_id` of 2 requests", "Summary", renamed.answers == [correct]),
        ],
    }


def _rows(report: Report) -> list[int]:
    """The independent row numbers that Hollowtrace reported."""
    return [item.key["row"] for f in report.findings for item in f.instances if item.key]


if __name__ == "__main__":
    sys.exit(main(run, case_id="chicago-311", packages=("openai",)))
