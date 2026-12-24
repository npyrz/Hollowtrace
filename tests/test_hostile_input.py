"""Input that nobody sends by accident must not hide a loss, crash a check or reach the terminal."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from hollowtrace import ContextRecorder, Workspace, check_memory, github
from hollowtrace.contextloss.requests import read_request
from hollowtrace.contextloss.trace import read_trace
from hollowtrace.render import render
from hollowtrace.report import CheckFailed
from hollowtrace.terminal import Terminal, printable
from tests.helpers import chat, compare_once

ROWS = [{"id": n} for n in range(5)]
MANY_DIGITS = "9" * 5000
DEEP = "[" * 100_000 + "]" * 100_000


def http(body: str) -> Any:
    url = SimpleNamespace(path="/v1/chat/completions")
    return SimpleNamespace(method="POST", url=url, read=body.encode)


@pytest.mark.parametrize("extra", [MANY_DIGITS, DEEP], ids=["many digits", "deep"])
def test_a_request_beyond_the_parser_does_not_hide_a_loss(extra: str) -> None:
    recorder = ContextRecorder()
    recorder.tool_result("c1", ROWS)
    recorder.on_http_request(http(json.dumps(chat(("c1", json.dumps(ROWS))))))
    lossy = json.dumps(chat(("c1", json.dumps(ROWS[:1]))))
    recorder.on_http_request(http(f'{lossy[:-1]}, "seed": {extra}}}'))
    report = recorder.check()
    assert [error.code for error in report.errors] == ["capture-unavailable"]


def test_a_body_that_is_not_json_is_still_ignored() -> None:
    recorder = ContextRecorder()
    for body in ("name=value", "", '{"messages": ['):
        recorder.on_http_request(http(body))
    assert recorder.events == ()


@pytest.mark.parametrize(
    ("raw", "sent"), [(DEEP, "x"), ([1], DEEP), ([1], "[" * 100_000)], ids=["raw", "sent", "cut"]
)
def test_deep_nesting_is_incomplete(raw: Any, sent: str) -> None:
    report = compare_once(raw, sent)
    assert [error.code for error in report.errors] == ["capture-unavailable"]


def test_a_deep_conversation_does_not_stop_the_others() -> None:
    recorder = ContextRecorder()
    recorder.tool_result("c1", DEEP, trace_id="deep")
    recorder.request(chat(("c1", "x")), trace_id="deep")
    recorder.tool_result("c1", ROWS, trace_id="other")
    recorder.request(chat(("c1", json.dumps(ROWS[:4]))), trace_id="other")
    report = recorder.check()
    assert [error.where["trace_id"] for error in report.errors] == ["deep"]
    assert [finding.where["trace_id"] for finding in report.findings] == ["other"]


def test_a_number_with_too_many_digits_ends_the_readable_part() -> None:
    report = compare_once([1, 2, 3], f"[1, 2, {MANY_DIGITS}]")
    assert [finding.code for finding in report.findings] == ["broken-json", "missing-record"]


@pytest.mark.parametrize("wrong", [True, 1.5, "text", {"id": "c1"}])
def test_calls_of_the_wrong_type(wrong: Any) -> None:
    output = {"role": "tool", "tool_call_id": "c1", "content": "[1]"}
    for body in (
        {"messages": [{"role": "assistant", "tool_calls": wrong}, output]},
        {"tool_calls": wrong, "tool_outputs": [{"call_id": "c1", "content": "[1]"}]},
    ):
        view = read_request(body)
        assert view is not None
        assert [found.call_id for found in view.outputs] == ["c1"]


@pytest.mark.parametrize("wrong", [["c1"], {"a": 1}])
def test_ids_of_the_wrong_type(wrong: Any) -> None:
    call = {"functionCall": {"id": wrong, "name": "t", "args": {}}}
    answer = {"functionResponse": {"id": wrong, "name": "t", "response": {"a": 1}}}
    loose = {"functionResponse": {"name": "t", "response": {"a": 1}}}
    view = read_request({"contents": [{"parts": [call]}, {"parts": [answer, loose]}]})
    assert view is not None
    assert not view.outputs


def test_an_aws_request_that_cannot_be_read() -> None:
    recorder = ContextRecorder()
    recorder.on_aws_request(SimpleNamespace(url="https://example/converse", body=b"{}"))
    assert [event.payload for event in recorder.events] == [None]


def swapped(call_id: str, tool: str) -> ContextRecorder:
    recorder = ContextRecorder()
    recorder.tool_result("b", [1, 2], tool=tool)
    recorder.tool_result(call_id, [3, 4], tool=tool)
    recorder.request(chat(("b", "[3, 4]"), (call_id, "[1, 2]")))
    return recorder


def test_names_and_ids_cannot_control_the_terminal() -> None:
    report = swapped("a\n::add-mask::x\x1b[2J", "t\x1b]0;title\x07\r").check(target="x\n::error::y")
    text = render(report, Terminal())
    with pytest.raises(CheckFailed) as failed:
        report.require_clean()
    for shown in (text, str(failed.value)):
        assert not any(line.lstrip().startswith("::") for line in shown.splitlines())
        assert not any(char in shown for char in "\x1b\x07\r")
    assert "\\x1b" in text


def test_the_older_command_syntax_of_github_actions() -> None:
    """The runner finds ``##[name]`` anywhere in a line, so JSON needs the same care."""
    call_id = "x ##[add-mask]y"
    report = swapped(call_id, call_id).check(target=call_id)
    with pytest.raises(CheckFailed) as failed:
        report.require_clean()
    for shown in (render(report, Terminal()), str(failed.value), report.to_json()):
        assert "##[" not in shown
    assert json.loads(report.to_json())["target"] == call_id


def test_the_github_summary_takes_any_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    page = tmp_path / "summary.md"
    monkeypatch.setenv(github.VARIABLE, str(page))
    name = "t\ud800\x1b[2J\n\n::error::y ##[error]z"
    report = swapped(name, name).check(target=name)
    assert github.write_summary(report)
    command = github.annotation(report)
    assert command is not None
    command.encode()
    shown = page.read_text(encoding="utf-8")
    assert "\x1b" not in shown + command
    assert "##[" not in shown + command
    assert len(command.splitlines()) == 1


@pytest.mark.parametrize("length", range(40, 80))
def test_wrapping_never_starts_a_line_with_a_command(length: int) -> None:
    for text in ("x" * length + "::error::y", "x" * length + " ::error::y"):
        first, *rest = Terminal(width=60).labelled("tool", text).splitlines()
        assert first.startswith("    tool")
        assert not any(line.lstrip().startswith("::") for line in rest)


def test_printable_keeps_ordinary_text() -> None:
    assert printable("Zoë 注文 60 of 100 – ok") == "Zoë 注文 60 of 100 – ok"
    assert printable("a\tb\ud800\u202e") == "a b\\ud800\\u202e"


def test_a_trace_with_other_line_separators(tmp_path: Path) -> None:
    value = "one\u2028two\u0085three"
    lines = [
        {"hollowtrace_trace": 1},
        {"event": "tool_result", "call_id": "c1", "value": value},
        {"event": "end", "events": 1},
    ]
    path = tmp_path / "run.jsonl"
    text = "\n".join(json.dumps(line, ensure_ascii=False) for line in lines)
    path.write_text(text, encoding="utf-8")
    [event] = read_trace(path)
    assert event.value() == value


def link(at: Path, to: Path) -> None:
    if sys.platform == "win32":  # a junction needs no special rights
        command = ["cmd", "/c", "mklink", "/J", str(at), str(to)]
        subprocess.run(command, check=True, capture_output=True)
    else:
        at.symlink_to(to, target_is_directory=True)


@pytest.mark.parametrize("moment", ["open", "delete"])
def test_a_linked_data_directory_is_refused(tmp_path: Path, moment: str) -> None:
    """Before the backup, or between the backup and the restore."""
    mine = tmp_path / "mine"
    mine.mkdir()
    (mine / "keep.txt").write_text("keep")
    linked: list[Path] = []

    class Store:
        def __init__(self, workspace: Workspace) -> None:
            self.data = workspace.data
            self.replace("open")

        def replace(self, now: str) -> None:
            if now == moment and not linked:
                kept = [(file.name, file.read_text()) for file in self.data.iterdir()]
                for name, _ in kept:
                    (self.data / name).unlink()
                self.data.rmdir()
                link(self.data, mine)
                linked.append(self.data)
                for name, text in kept:
                    (self.data / name).write_text(text)

        def add(self, memory_id: str, text: str) -> None:
            (self.data / f"{memory_id}.memory").write_text(text)

        def delete(self, memory_id: str) -> None:
            self.replace("delete")
            (self.data / f"{memory_id}.memory").unlink()

        def search(self, query: str) -> list[str]:
            return [file.read_text() for file in self.data.glob("*.memory")]

        def close(self) -> None: ...

    report = check_memory(Store, scenarios=["backup-restore"])
    assert linked
    assert [error.code for error in report.errors] == ["workspace-error"]
    assert (mine / "keep.txt").read_text() == "keep"
    assert (mine / "retained.memory").exists()  # nothing in there was cleared
