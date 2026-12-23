"""ContextLoss on two pinned multi-turn, long-context tasks from BFCL v4.

The questions, reference calls and tool simulators are upstream's. The agent replays the
reference calls, so this measures Hollowtrace and is not a leaderboard score.
"""

from __future__ import annotations

import ast
import importlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agent import Call, Capture, Conversation, Recording, Script, Tools, View, converse
from harness import Case, fixture, hidden_loss, main

from hollowtrace import Report

FIXTURE = "bfcl.json"
FILES = "multi_turn_long_context_0"
TRIP = "multi_turn_long_context_95"

ROOT = "berkeley-function-call-leaderboard"
SIMULATORS = "bfcl_eval.eval_checker.multi_turn_eval.func_source_code"
MODULES = {
    "GorillaFileSystem": "gorilla_file_system",
    "MessageAPI": "message_api",
    "VehicleControlAPI": "vehicle_control",
}


# The scripted agents ---------------------------------------------------------------------------


def replay(turns: list[list[dict[str, Any]]]) -> Script:
    """Make the reference calls of every turn, one request per turn."""
    number = 0
    for turn in turns:
        calls = []
        for call in turn:
            number += 1
            calls.append(Call(f"call_{number}", call["tool"], call["arguments"]))
        yield calls
        yield "Done."


def plan_trip(turns: list[list[dict[str, Any]]]) -> Script:
    """The same, except that the distance needs two postal codes the model has to read.

    One was looked up a turn earlier. Without it there is nothing to compute.
    """
    brake, start = turns[0]
    yield [Call("call_1", brake["tool"], brake["arguments"]), Call("call_2", **start)]
    yield "The engine is running."
    yield [Call("call_3", **turns[1][0])]
    yield "I looked up the postal code."
    view: View = yield [Call("call_4", **turns[2][0])]
    here, there = view.result("call_3"), view.result("call_4")
    if here is None or there is None:
        yield "I no longer have the first postal code, so I cannot compute the distance."
        yield "There is no distance to send."
        yield "No messages were sent."
        return
    arguments = {"cityA": here["zipcode"], "cityB": there["zipcode"]}
    yield [Call("call_5", "estimate_distance", arguments)]
    yield "I computed the distance."
    yield [Call("call_6", **turns[3][0])]
    yield "The message is on its way."
    yield [Call("call_7", **turns[4][0])]
    yield "These are your messages."


# Upstream --------------------------------------------------------------------------------------


def _rows(live: Path, name: str) -> dict[str, dict[str, Any]]:
    path = live / "bfcl" / ROOT / "bfcl_eval" / "data" / name
    with path.open(encoding="utf-8") as lines:
        return {row["id"]: row for row in map(json.loads, lines)}


def simulator(live: Path, task_id: str) -> Tools:
    """Upstream's own simulators, loaded with the task's initial state."""
    source = str(live / "bfcl" / ROOT)
    if source not in sys.path:
        sys.path.insert(0, source)
    task = _rows(live, "BFCL_v4_multi_turn_long_context.json")[task_id]
    tools: dict[str, Callable[..., Any]] = {}
    for name in task["involved_classes"]:
        if name not in MODULES:  # the replayed turns never call it
            continue
        instance = getattr(importlib.import_module(f"{SIMULATORS}.{MODULES[name]}"), name)()
        initial = json.loads(json.dumps(task["initial_config"].get(name, {})))
        instance._load_scenario(initial, long_context=True)
        tools |= {n: getattr(instance, n) for n in dir(instance) if not n.startswith("_")}
    return lambda tool, arguments: json.loads(json.dumps(tools[tool](**arguments)))


def reference_turns(live: Path, task_id: str) -> list[list[dict[str, Any]]]:
    """Upstream's reference calls, parsed with keyword arguments."""
    answers = _rows(live, "possible_answer/BFCL_v4_multi_turn_long_context.json")[task_id]
    return [[_parse(call) for call in turn] for turn in answers["ground_truth"]]


def _parse(source: str) -> dict[str, Any]:
    node = ast.parse(source, mode="eval").body
    assert isinstance(node, ast.Call)
    assert isinstance(node.func, ast.Name)
    arguments = {word.arg: ast.literal_eval(word.value) for word in node.keywords}
    if node.args:  # upstream writes sort('final_report.pdf') with a positional argument
        arguments["file_name"] = ast.literal_eval(node.args[0])
    return {"tool": node.func.id, "arguments": arguments}


# The checks ------------------------------------------------------------------------------------


def _play(
    task: dict[str, Any],
    tools: Tools,
    *,
    forward: Callable[[Call, Any], Any] = lambda _, result: result,
    prepare: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] = lambda messages: messages,
) -> Conversation:
    script = plan_trip if task["id"] == TRIP else replay
    return converse(
        script(task["turns"]), task["questions"], tools, forward=forward, prepare=prepare
    )


def forget_first_postal_code(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """History handling that loses one old result but keeps the call that asked for it."""
    latest = max(n for n, message in enumerate(messages) if message["role"] == "user")
    return [
        message
        for n, message in enumerate(messages)
        if n > latest or message.get("tool_call_id") != "call_3"
    ]


def cut_in_half(tool: str, call_id: str) -> Callable[[Call, Any], Any]:
    """Middleware that cuts the serialized text of one result in the middle."""

    def forward(call: Call, result: Any) -> Any:
        if (call.tool, call.call_id) != (tool, call_id):
            return result
        text = json.dumps(result)
        return text[: len(text) // 2]

    return forward


def run(case: Case) -> None:
    """Corrupt one response, drop one earlier result, and check that nothing else is blamed."""
    frozen = {task["id"]: task for task in fixture(FIXTURE)["tasks"]}

    def play(task_id: str, **faults: Any) -> tuple[Conversation, list[dict[str, Any]]]:
        task = frozen[task_id]
        live = simulator(case.live, task_id) if case.live else Recording(task["calls"])
        capture = Capture(live)
        return _play(task, capture, **faults), capture.calls

    sizes = [len(json.dumps(call["result"])) for task in frozen.values() for call in task["calls"]]
    results = compared = 0
    for name, task_id in (("files", FILES), ("trip", TRIP)):
        if case.live:
            case.equal(
                f"{name}: reference calls match the frozen ones",
                "observation",
                reference_turns(case.live, task_id) == frozen[task_id]["turns"],
                True,
            )
        talk, calls = play(task_id)
        report = talk.recorder.check()
        results += len(calls)
        compared += report.details["comparisons"]
        case.equal(
            f"{name}: tool results match the recording",
            "observation",
            calls == frozen[task_id]["calls"],
            True,
        )
        case.report(f"{name}: every turn intact", "control", report, status="clean")

    # Turn 2 greps a long file. The result reaches the model cut in half.
    talk, _ = play(FILES, forward=cut_in_half("grep", "call_5"))
    report = talk.recorder.check()
    case.report(
        "files: grep result cut in half",
        "fault",
        report,
        status="violation",
        findings=[
            "broken-json: grep call_5 $ x1 in request 4, 5, 6, 7, 8",
            "missing-record: grep call_5 $.matching_lines[*] x1 in request 4, 5, 6, 7, 8",
        ],
    )
    case.equal("files: first affected turn", "fault", _first_turn(talk, report), 2)
    case.equal(
        "files: other calls, including four to cd",
        "fault",
        _statuses(report, except_for="call_5"),
        ["intact"],
    )

    # Turn 3 needs the postal code from turn 2, but the history handling lost it.
    talk, _ = play(TRIP, prepare=forget_first_postal_code)
    report = talk.recorder.check()
    case.report(
        "trip: result from turn 2 missing in turn 3",
        "fault",
        report,
        status="violation",
        findings=[
            "missing-result: get_zipcode_based_on_city call_3 $ x1 in request 5, 6, 7, 8",
        ],
    )
    case.equal("trip: first affected turn", "fault", _first_turn(talk, report), 3)
    case.equal(
        "trip: the second call to the same tool stays clean",
        "fault",
        _statuses(report, except_for="call_3"),
        ["intact"],
    )
    finished = any(action["tool"] == "estimate_distance" for action in talk.actions)
    case.equal("trip: the agent could not finish", "observation", finished, False)

    for name, task_id in (("files", FILES), ("trip", TRIP)):
        talk, _ = play(task_id)
        case.report(f"{name}: corrected", "corrected", talk.recorder.check(), status="clean")
    case.numbers = {
        "tasks": len(frozen),
        "turns": sum(len(task["turns"]) for task in frozen.values()),
        "tool_results": results,
        "comparisons": compared,
        "smallest_result": min(sizes),
        "largest_result": max(sizes),
        "outcomes": [hidden_loss("a postal code from turn 2", "Task finished", finished)],
    }


def _first_turn(talk: Conversation, report: Report) -> int:
    """The conversation turn of the first request that shows a loss."""
    first = min(number for finding in report.findings for number in finding.where["requests"])
    requests = [event.value() for event in talk.recorder.events if event.kind == "request"]
    return sum(message["role"] == "user" for message in requests[first - 1]["messages"])


def _statuses(report: Report, *, except_for: str) -> list[str]:
    return sorted({c["status"] for c in report.details["calls"] if c["call_id"] != except_for})


def freeze(live: Path, _: str | None) -> dict[str, Any]:
    """Record the live simulators once. The test suite replays this file."""
    questions = _rows(live, "BFCL_v4_multi_turn_long_context.json")
    tasks = []
    for task_id in (FILES, TRIP):
        task: dict[str, Any] = {
            "id": task_id,
            "questions": [turn[0]["content"] for turn in questions[task_id]["question"]],
            "turns": reference_turns(live, task_id),
        }
        capture = Capture(simulator(live, task_id))
        _play(task, capture)
        tasks.append({**task, "calls": capture.calls})
    return {"tasks": tasks}


if __name__ == "__main__":
    sys.exit(main(run, case_id="bfcl", packages=("openai",), freeze=(FIXTURE, freeze)))
