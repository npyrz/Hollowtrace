"""Raw values must not reach reports, exceptions, reprs or logs unless asked for."""

from __future__ import annotations

import json
import logging
from typing import Any

import pytest

from hollowtrace import CheckFailed, ContextPolicy, ContextRecorder, Report
from tests.helpers import chat

S = "SENTINEL"


def everything(report: Report) -> str:
    try:
        report.require_clean()
        failure = ""
    except CheckFailed as error:
        failure = str(error) + repr(error)
    return report.to_json() + repr(report) + str(report) + failure


@pytest.mark.parametrize(
    ("raw", "sent"),
    [
        ({"rows": [{"id": f"{S}-1", "v": S}, {"id": f"{S}-2"}]}, {"rows": [{"id": f"{S}-2"}]}),
        ({"a": S}, {"a": S + "x"}),
        ({"a": 1}, {"a": S}),
        ({"a": S}, json.dumps({"a": S})[:-4]),
        ({"a": S}, f"{{'a': '{S}\\q'"),
        ({"a": S}, f"summary mentioning {S}"),
        (f"{S} " * 40, f"{S} " * 10),
        ({f"{S}@example.com": 1}, {}),
        ({f"{S}_12345": {"a": S}}, {f"{S}_12345": {}}),
        ([{"name": S}, {"name": S + "2"}, {"name": S + "3"}], [{"name": S + "9"}]),
        ({"a": 1}, {"a": 1, "b": S}),
        ({"a": [S]}, {"a": [S, S]}),
    ],
)
def test_default_reports_hold_no_values(
    raw: Any, sent: Any, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    caplog.set_level(logging.DEBUG)
    recorder = ContextRecorder()
    recorder.tool_result("c1", raw, tool="t")
    recorder.stage("s", "c1", raw)
    recorder.request(chat(("c1", sent if isinstance(sent, str) else json.dumps(sent))))
    report = recorder.check(ContextPolicy())
    assert not report.ok
    printed = capsys.readouterr()
    shown = everything(report) + caplog.text + printed.out + printed.err + repr(recorder.events)
    assert S not in shown


def test_a_failing_converter_does_not_leak() -> None:
    def explode(_: Any) -> Any:
        raise RuntimeError(f"could not convert {S}")

    recorder = ContextRecorder(to_json=explode)
    recorder.tool_result("c1", {"a": object()}, tool="t")
    recorder.request(f'{{"messages": "{S}')
    assert S not in everything(recorder.check())


def test_show_keys_reveals_keys_but_still_no_other_values() -> None:
    recorder = ContextRecorder()
    recorder.tool_result("c1", [{"id": "K1", "v": S}, {"id": "K2", "v": S}], tool="t")
    recorder.request(chat(("c1", json.dumps([{"id": "K2", "v": S}]))))
    text = recorder.check().to_json(show_keys=True)
    assert "K1" in text
    assert S not in text
