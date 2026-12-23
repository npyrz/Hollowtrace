"""ContextLoss on one pinned τ²-bench task from each of three domains.

The simulators, databases and tasks are upstream's. The agent is scripted, and it can only act
on what its request body shows. This is not a benchmark score.
"""

from __future__ import annotations

import json
import os
import sys
import types
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent import Call, Capture, Conversation, Recording, Script, Tools, View, converse
from harness import Case, fixture, hidden_loss, main

from hollowtrace import Report

FIXTURE = "tau2_bench.json"
PAYMENT = "$.payment_history[*].payment_method_id"


# The scripted agents ---------------------------------------------------------------------------


def rename_passenger() -> Script:
    """Airline task 40: change one passenger's last name and keep the rest of the booking."""
    view: View = yield [Call("call_1", "get_reservation_details", {"reservation_id": "3RK2T9"})]
    booking = view.result("call_1")
    passengers = [
        {**p, "last_name": "Garcia"} if p["first_name"] == "Mei" else p
        for p in booking["passengers"]
    ]
    arguments = {"reservation_id": "3RK2T9", "passengers": passengers}
    yield [Call("call_2", "update_reservation_passengers", arguments)]
    yield "The passenger is now Mei Garcia."


def refund_item() -> Script:
    """Retail task 5: return a water bottle and refund the original payment method."""
    who = {"first_name": "Mei", "last_name": "Kovacs", "zip": "28236"}
    view: View = yield [Call("call_1", "find_user_id_by_name_zip", who)]
    view = yield [Call("call_2", "get_user_details", {"user_id": view.result("call_1")})]
    order_id = view.result("call_2")["orders"][0]
    view = yield [Call("call_3", "get_order_details", {"order_id": order_id})]
    order = view.result("call_3")
    bottle = next(item for item in order["items"] if item["name"] == "Water Bottle")
    paid_with = order["payment_history"][0].get("payment_method_id")
    if paid_with is None:
        yield "I cannot see how this order was paid, so I did not refund anything."
        return
    arguments = {
        "order_id": order_id,
        "item_ids": [bottle["item_id"]],
        "payment_method_id": paid_with,
    }
    yield [Call("call_4", "return_delivered_order_items", arguments)]
    yield "The refund goes back to the original payment method."


def refuel_data() -> Script:
    """Telecom: the customer used up their data, so add 2 GB and quote the plan's price."""
    phone = "555-123-2002"
    view: View = yield [Call("call_1", "get_customer_by_phone", {"phone_number": phone})]
    customer = view.result("call_1")
    lines = [
        Call(f"call_{n}", "get_details_by_id", {"id": line_id})
        for n, line_id in enumerate(customer["line_ids"], start=2)
    ]
    view = yield lines
    line = next(
        found
        for found in (view.result(call.call_id) for call in lines)
        if found["phone_number"] == phone
    )
    view = yield [Call("call_5", "get_details_by_id", {"id": line["plan_id"]})]
    price = view.result("call_5").get("data_refueling_price_per_gb")
    arguments = {
        "customer_id": customer["customer_id"],
        "line_id": line["line_id"],
        "gb_amount": 2.0,
    }
    yield [Call("call_6", "refuel_data", arguments)]
    if price is None:
        yield "I added 2 GB. I cannot tell you what it costs."
    else:
        yield f"I added 2 GB for ${2 * price:.2f}."


# What gets dropped -----------------------------------------------------------------------------


def _drop_cabin(result: Any) -> None:
    del result["cabin"]


def _drop_payment_method(result: Any) -> None:
    del result["payment_history"][0]["payment_method_id"]


def _drop_price(result: Any) -> None:
    del result["data_refueling_price_per_gb"]


@dataclass(frozen=True)
class Task:
    domain: str
    task_id: str
    question: str
    script: Callable[[], Script]
    lost_from: str
    drop: Callable[[Any], None]
    finding: str
    outcome_survives: bool


TASKS = (
    Task(
        "airline",
        "40",
        "Please correct the last name of the second passenger on reservation 3RK2T9.",
        rename_passenger,
        "call_1",
        _drop_cabin,
        "missing-field: get_reservation_details call_1 $.cabin x1 in request 2, 3",
        True,
    ),
    Task(
        "retail",
        "5",
        "I want to return the water bottle and get my money back.",
        refund_item,
        "call_3",
        _drop_payment_method,
        f"missing-field: get_order_details call_3 {PAYMENT} x1 in request 4",
        False,
    ),
    Task(
        "telecom",
        "[mobile_data_issue]data_usage_exceeded[PERSONA:Easy]",
        "My mobile data stopped working. Please add 2 GB.",
        refuel_data,
        "call_5",
        _drop_price,
        "missing-field: get_details_by_id call_5 $.data_refueling_price_per_gb x1 in request 4, 5",
        True,
    ),
)


# Upstream --------------------------------------------------------------------------------------


class Simulator:
    """One upstream domain: its tools, its task and its database."""

    def __init__(self, live: Path, task: Task) -> None:
        root = live / "tau2-bench"
        _prepare_import(root)
        from tau2.domains.airline.data_model import FlightDB
        from tau2.domains.airline.tools import AirlineTools
        from tau2.domains.retail.data_model import RetailDB
        from tau2.domains.retail.tools import RetailTools
        from tau2.domains.telecom.data_model import TelecomDB
        from tau2.domains.telecom.tools import TelecomTools

        database, toolkit, file = {
            "airline": (FlightDB, AirlineTools, "db.json"),
            "retail": (RetailDB, RetailTools, "db.json"),
            "telecom": (TelecomDB, TelecomTools, "db.toml"),
        }[task.domain]
        folder = root / "data" / "tau2" / "domains" / task.domain
        self.tools = toolkit(database.load(str(folder / file)))
        name = "tasks_small.json" if task.domain == "telecom" else "tasks.json"
        tasks = json.loads((folder / name).read_text(encoding="utf-8"))
        self.task = next(t for t in tasks if t["id"] == task.task_id)
        for action in ((self.task["initial_state"] or {}).get("initialization_actions")) or ():
            if action["env_type"] == "assistant":
                getattr(self.tools, action["func_name"])(**action["arguments"])

    def __call__(self, tool: str, arguments: dict[str, Any]) -> Any:
        result = self.tools.use_tool(tool, **arguments)
        return json.loads(json.dumps(result, default=lambda value: value.model_dump(mode="json")))

    @property
    def state(self) -> str:
        return str(self.tools.get_db_hash())

    def play_reference(self) -> str:
        """The database state after upstream's own reference actions."""
        for action in self.task["evaluation_criteria"]["actions"]:
            if action.get("requestor", "assistant") == "assistant":
                self(action["name"], action["arguments"])
        return self.state


def _prepare_import(root: Path) -> None:
    source = str(root / "src")
    if source not in sys.path:
        sys.path.insert(0, source)
        os.environ["TAU2_DATA_DIR"] = str(root / "data")
        # Upstream looks for a .env file in every parent directory. Nothing here may read one.
        silent = types.ModuleType("dotenv")
        silent.load_dotenv = lambda *_, **__: False  # type: ignore[attr-defined]
        sys.modules["dotenv"] = silent
        from loguru import logger

        logger.disable("tau2")


# The checks ------------------------------------------------------------------------------------


def _play(task: Task, tools: Tools, *, broken: bool) -> Conversation:
    def forward(call: Call, result: Any) -> Any:
        if broken and call.call_id == task.lost_from:
            task.drop(result)
        return result

    return converse(task.script(), [task.question], tools, forward=forward)


@dataclass(frozen=True)
class Attempt:
    """One run of a task: Hollowtrace's report next to the task's own outcome."""

    report: Report
    calls: list[dict[str, Any]]
    reached_expected_state: bool


def attempt(case: Case, task: Task, recording: dict[str, Any], *, broken: bool) -> Attempt:
    """Run a task against the live simulator, or against its recording in the test suite.

    Live, the outcome is the database state. A recording has no database, so there the outcome
    is whether the agent made exactly the reference changes.
    """
    simulator = Simulator(case.live, task) if case.live else None
    capture = Capture(simulator or Recording(recording["calls"]))
    talk = _play(task, capture, broken=broken)
    if simulator:
        reached = simulator.state == recording["expected_state"]
    else:
        changing = {write["tool"] for write in recording["writes"]}
        reached = [a for a in talk.actions if a["tool"] in changing] == recording["writes"]
    return Attempt(talk.recorder.check(), capture.calls, reached)


def run(case: Case) -> None:
    """Replay an airline, a retail and a telecom task, intact and with one field removed."""
    frozen = fixture(FIXTURE)
    results = compared = 0
    outcomes = []
    for task in TASKS:
        name, recording = task.domain, frozen[task.domain]
        intact = attempt(case, task, recording, broken=False)
        results += len(intact.calls)
        compared += intact.report.details["comparisons"]
        if case.live:
            case.equal(
                f"{name}: upstream's reference actions lead to the frozen database state",
                "observation",
                Simulator(case.live, task).play_reference() == recording["expected_state"],
                True,
            )
            case.equal(
                f"{name}: live results match the recording",
                "observation",
                intact.calls == recording["calls"],
                True,
            )
        case.report(f"{name}: nothing removed", "control", intact.report, status="clean")
        case.equal(
            f"{name}: expected database state reached",
            "control",
            intact.reached_expected_state,
            True,
        )

        lossy = attempt(case, task, recording, broken=True)
        case.report(
            f"{name}: one field removed",
            "fault",
            lossy.report,
            status="violation",
            findings=[task.finding],
        )
        case.equal(
            f"{name}: expected database state reached despite the loss",
            "observation",
            lossy.reached_expected_state,
            task.outcome_survives,
        )
        lost = f"`{lossy.report.findings[0].where['path'].rpartition('.')[2]}` in {name}"
        outcomes.append(hidden_loss(lost, "Database state", lossy.reached_expected_state))

        corrected = attempt(case, task, recording, broken=False)
        case.report(f"{name}: corrected", "corrected", corrected.report, status="clean")
    case.numbers = {
        "tasks": len(TASKS),
        "tool_results": results,
        "comparisons": compared,
        "outcomes": outcomes,
    }


def freeze(live: Path, _: str | None) -> dict[str, Any]:
    """Record the live simulators once. The test suite replays this file."""
    frozen = {}
    for task in TASKS:
        simulator = Simulator(live, task)
        capture = Capture(simulator)
        _play(task, capture, broken=False)
        frozen[task.domain] = {
            "task_id": task.task_id,
            "expected_state": Simulator(live, task).play_reference(),
            "writes": [
                {"tool": action["name"], "arguments": action["arguments"]}
                for action in simulator.task["evaluation_criteria"]["actions"]
                if simulator.tools.tool_mutates_state(action["name"])
            ],
            "calls": capture.calls,
        }
    return frozen


if __name__ == "__main__":
    sys.exit(main(run, case_id="tau2-bench", packages=("openai",), freeze=(FIXTURE, freeze)))
