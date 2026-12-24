"""ActionLoss: the arguments that the model gave, against those that the tool received."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Any

import pytest

from hollowtrace import Allow, ContextPolicy, ContextRecorder, Report
from hollowtrace.contextloss import check_events, read_trace
from hollowtrace.contextloss.trace import Event
from hollowtrace.github import summary
from hollowtrace.render import render
from hollowtrace.terminal import Terminal
from tests.helpers import codes

Function = Callable[..., Any]
DONE = {"ok": True}


def request(calls: list[tuple[str, dict[str, Any]]], outputs: list[Any]) -> dict[str, Any]:
    return {
        "tool_calls": [{"id": i, "name": "refund", "arguments": a} for i, a in calls],
        "tool_outputs": [
            {"call_id": i, "content": json.dumps(o)}
            for (i, _), o in zip(calls, outputs, strict=True)
        ],
    }


def check(
    given: dict[str, Any],
    function: Function,
    *args: Any,
    policy: ContextPolicy | None = None,
    **kwargs: Any,
) -> Report:
    """The model gives some arguments, and the application calls the function with others."""
    recorder = ContextRecorder()
    result = recorder.tool(name="refund")(function)(*args, **kwargs)
    recorder.request(request([("c1", given)], [result]))
    return recorder.check(policy)


def refund(order: Any = None, amount: Any = None, **more: Any) -> dict[str, bool]:
    return DONE


def strict(order: int, amount: float) -> dict[str, bool]:
    return DONE


class TestLosses:
    def test_an_argument_that_never_arrives(self) -> None:
        def pay(order: int, **options: Any) -> dict[str, bool]:
            return DONE

        report = check({"order": 87, "amount": 50}, pay, order=87)
        assert (report.exit_code, codes(report)) == (1, [("missing-argument", "$.amount", 1)])
        assert report.findings[0].message == "The argument amount never reached the tool"
        assert report.details["arguments_compared"] == 1

    def test_the_function_used_its_default(self) -> None:
        def pay(order: int, amount: str = "everything") -> dict[str, bool]:
            return DONE

        [finding] = check({"order": 87, "amount": 50}, pay, 87).findings
        assert finding.message.endswith("never reached the tool, so it used its default")

    @pytest.mark.parametrize(
        ("given", "got"),
        [(50, 5), ("50 EUR", "50"), (True, False), (50, None), ([1], [2]), ("007", 7), ("a", "")],
    )
    def test_another_value(self, given: Any, got: Any) -> None:
        report = check({"order": 87, "amount": given}, refund, order=87, amount=got)
        assert [f.code for f in report.findings] == ["changed-argument"]
        assert report.exit_code == 1

    def test_a_nested_field(self) -> None:
        given = {"order": 87, "amount": {"value": 50, "currency": "EUR"}}
        report = check(given, refund, order=87, amount={"value": 50})
        assert codes(report) == [("missing-argument", "$.amount.currency", 1)]

    def test_items_of_a_list(self) -> None:
        rows = [{"id": n} for n in range(5)]
        report = check({"order": rows}, refund, order=rows[:2])
        assert codes(report) == [("missing-argument", "$.order[*]", 3)]
        assert report.findings[0].message == "3 of 5 items in order[*] never reached the tool"
        report = check({"order": ["a"]}, refund, order=["a", "b"])
        assert codes(report) == [("changed-argument", "$.order", 1)]

    def test_the_only_argument(self) -> None:
        assert codes(check({"order": 87}, refund)) == [("missing-argument", "$.order", 1)]


class Level(Enum):
    HIGH = "high"


@dataclass
class Refund:
    order: int
    amount: float
    currency: str = "EUR"


class TestNoFalseAlarms:
    @pytest.mark.parametrize(
        ("given", "got"),
        [
            ("5", 5),
            (5, "5"),
            (5, 5.0),
            ("50.00", 50.0),
            (50.1, Decimal("50.10")),
            ("true", True),
            ("high", Level.HIGH),
            ("2026-12-24", date(2026, 12, 24)),
            ("2026-12-24T10:00:00Z", datetime.fromisoformat("2026-12-24T10:00:00+00:00")),
            ("src/app.py", Path("src/app.py")),
            ([2, 1], {1, 2}),
            (["1", "2"], [1, 2]),
            ({"a": "1"}, {"a": 1, "filled_in": None}),
            ({"a": 1, "b": None}, {"a": 1}),
            ({"a": 1}, '{"a": 1}'),
            ('{"a": 1}', {"a": 1}),
            (None, None),
        ],
    )
    def test_a_conversion(self, given: Any, got: Any) -> None:
        report = check({"order": 87, "amount": given}, refund, order=87, amount=got)
        assert (report.status, report.findings, report.errors) == ("clean", (), ())

    def test_arguments_that_the_application_adds(self) -> None:
        assert check({"order": 87}, refund, order=87, session=object(), tenant=9).ok

    def test_null_means_not_given(self) -> None:
        assert check({"order": 87, "note": None}, refund, order=87).ok

    def test_leaving_out_a_value_that_is_the_default(self) -> None:
        def search(text: str, limit: int = 10) -> list[int]:
            return [1]

        assert check({"text": "a", "limit": 10}, search, "a").ok
        assert check({"text": "a", "limit": 20}, search, "a").exit_code == 1

    def test_one_object_or_json_text_for_all_arguments(self) -> None:
        given = {"order": 87, "amount": 50}

        def whole(arguments: Any) -> dict[str, bool]:
            return DONE

        for value in (Refund(87, 50), given, json.dumps(given)):
            assert check(given, whole, value).ok
        report = check(given, whole, {"order": 87})
        assert codes(report) == [("missing-argument", "$.amount", 1)]

    def test_a_rejected_call_that_the_model_repeats(self) -> None:
        recorder = ContextRecorder()
        pay = recorder.tool(name="refund")(strict)
        with pytest.raises(TypeError):
            pay(order=87)
        pay(order=87, amount=50)
        calls = [("c1", {"order": 87}), ("c2", {"order": 87, "amount": 50})]
        recorder.request(request(calls, ["error", DONE]))
        assert recorder.check().ok


class TestUnclear:
    """Where an argument may have arrived, nothing is claimed, and the run is not clean."""

    def check(self, report: Report, code: str = "unclear-argument") -> None:
        assert (report.exit_code, report.findings) == (2, ())
        assert [e.code for e in report.errors] == [code]

    def test_the_value_arrives_under_another_name(self) -> None:
        self.check(check({"order": 87, "sum": 50}, refund, order=87, amount=50))

    def test_a_value_that_cannot_be_recorded(self) -> None:
        self.check(check({"order": 87, "amount": 50}, refund, order=87, amount=object()))

    def test_positional_values_without_names(self) -> None:
        self.check(check({"order": 87}, lambda *values: DONE, 87))

    def test_a_trace_from_an_older_version(self) -> None:
        run = {"arguments": {"order": 87}, "result": DONE}
        sent = request([("c1", {"order": 87, "amount": 50})], [DONE])
        events = [
            Event("tool_run", "t", tool="refund", payload=json.dumps(run)),
            Event("request", "t", payload=json.dumps(sent)),
        ]
        self.check(check_events(events))

    def test_neither_the_arguments_nor_the_result_match(self) -> None:
        recorder = ContextRecorder()
        recorder.tool(name="refund")(refund)(order=87)
        recorder.request(request([("c1", {"order": 87, "amount": 50})], ["Refunded"]))
        report = recorder.check()
        assert (report.exit_code, report.findings) == (2, ())
        assert {e.code for e in report.errors} == {"unmatched-run", "uncaptured-result"}

    def test_a_tie(self) -> None:
        recorder = ContextRecorder()
        pay = recorder.tool(name="refund")(refund)
        pay()
        pay()
        calls = [("c1", {"order": 1}), ("c2", {"order": 2})]
        recorder.request(request(calls, [DONE, DONE]))
        report = recorder.check()
        assert (report.exit_code, report.findings) == (2, ())


def test_parallel_calls_with_the_same_result_are_told_apart() -> None:
    recorder = ContextRecorder()
    pay = recorder.tool(name="refund")(refund)
    for order in (3, 1, 2):
        pay(order=order) if order == 2 else pay(order=order, amount=order * 10)
    calls = [(f"c{n}", {"order": n, "amount": n * 10}) for n in (1, 2, 3)]
    recorder.request(request(calls, [DONE] * 3))
    report = recorder.check()
    assert [(f.code, f.where["call_id"]) for f in report.findings] == [("missing-argument", "c2")]
    assert (report.errors, report.details["arguments_compared"]) == ((), 3)


@pytest.mark.parametrize("with_reply", [True, False])
def test_a_reply_is_a_better_witness_than_the_history(with_reply: bool) -> None:
    """Some SDKs give the arguments as an object, and the application may change that object."""
    call = {"type": "tool_use", "id": "c1", "name": "refund", "input": {"order": 87, "amount": 50}}
    recorder = ContextRecorder()
    if with_reply:
        recorder.reply({"content": [call]})
    del call["input"]["amount"]  # type: ignore[attr-defined]
    result = recorder.tool(name="refund")(refund)(**call["input"])  # type: ignore[arg-type]
    output = {"type": "tool_result", "tool_use_id": "c1", "content": json.dumps(result)}
    recorder.request({"messages": [{"content": [call]}, {"content": [output]}]})
    assert recorder.check().exit_code == int(with_reply)


def test_a_loss_on_each_side_is_reported_once() -> None:
    recorder = ContextRecorder()
    rows = [{"id": n} for n in range(5)]
    recorder.reply(
        {"content": [{"type": "tool_use", "id": "c1", "name": "refund", "input": {"order": 1}}]}
    )
    recorder.tool(name="refund")(lambda order=None: rows)()
    recorder.request(request([("c1", {})], [rows[:3]]))
    assert codes(recorder.check()) == [
        ("missing-argument", "$.order", 1),
        ("missing-record", "$[*]", 2),
    ]


def test_rules_allow_a_loss() -> None:
    given = {"order": 87, "amount": 50}
    missing = ContextPolicy(allow=[Allow("amount", "not supported yet", "missing-argument")])
    report = check(given, refund, order=87, policy=missing)
    assert (report.ok, len(report.suppressed), report.notes) == (True, 1, ())
    # A rule for results does not cover arguments.
    report = check(given, refund, order=87, policy=ContextPolicy(allow=[Allow("amount", "x")]))
    assert report.exit_code == 1
    capped = ContextPolicy(allow=[Allow("amount", "limit", "changed-argument", replacement=20)])
    assert check(given, refund, order=87, amount=20, policy=capped).ok
    assert check(given, refund, order=87, amount=21, policy=capped).exit_code == 1


def test_a_saved_trace_keeps_what_is_needed(tmp_path: Path) -> None:
    recorder = ContextRecorder()
    recorder.tool(name="refund")(refund)(order=87)
    recorder.request(request([("c1", {"order": 87, "amount": 50})], [DONE]))
    path = recorder.save(tmp_path / "run.jsonl", include_raw_values=True)
    assert check_events(read_trace(path)).findings == recorder.check().findings


def test_every_output_names_the_argument_and_no_value() -> None:
    given = {"order": "SENTINEL-1", "amount": "SENTINEL-2", "SENTINEL_12345": 1}
    report = check(given, refund, order="SENTINEL-3")
    text = render(report, Terminal())
    assert "between the model's call and the tool" in text
    page = summary(report)
    assert "model call" in page
    shown = text + page + report.to_json(show_keys=False) + repr(report)
    assert "amount" in shown
    assert "SENTINEL" not in shown


def test_a_clean_run_says_that_the_arguments_were_compared() -> None:
    text = render(check({"order": 87}, refund, order=87), Terminal())
    assert "Every argument reached its tool  1 call" in text
    assert "Every argument" not in render(check({}, refund), Terminal())


def test_one_of_several_calls_needs_an_argument_in_common() -> None:
    """Their results are the same, so without one, nothing says which call it was."""
    recorder = ContextRecorder()
    pay = recorder.tool(name="refund")(refund)
    pay(order=1)
    pay(order=5)
    recorder.request(request([("c1", {"order": 1}), ("c2", {"order": 2})], [DONE, DONE]))
    report = recorder.check()
    assert (report.exit_code, report.findings) == (2, ())
