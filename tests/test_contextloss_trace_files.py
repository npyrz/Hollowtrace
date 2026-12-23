"""Saved traces: opt-in, complete or refused, and never quoted in an error."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hollowtrace import ContextRecorder
from hollowtrace.contextloss import TraceError, check_events, read_trace
from tests.helpers import chat

SECRET = "sk-sentinel-7f3a9c"


@pytest.fixture
def saved(tmp_path: Path) -> Path:
    recorder = ContextRecorder()
    recorder.tool_result("c1", {"rows": [{"id": 1, "token": SECRET}, {"id": 2}]}, tool="t")
    recorder.stage("limit", "c1", {"rows": [{"id": 2}]})
    recorder.request(chat(("c1", '{"rows": [{"id": 2}]}')))
    return recorder.save(tmp_path / "run.trace.jsonl", include_raw_values=True)


def test_a_saved_trace_gives_the_same_report(saved: Path) -> None:
    report = check_events(read_trace(saved))
    assert [f.code for f in report.findings] == ["missing-record"]
    assert report.findings[0].where["transition"]["first_changed"] == "stage limit"


def test_saving_needs_an_explicit_opt_in(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="include_raw_values=True"):
        ContextRecorder().save(tmp_path / "x.jsonl")
    assert list(tmp_path.iterdir()) == []


def test_an_interrupted_save_keeps_the_old_file(
    saved: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = saved.read_bytes()
    monkeypatch.setattr("hollowtrace.contextloss.trace.dump_events", lambda _: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        ContextRecorder().save(saved, include_raw_values=True)
    assert saved.read_bytes() == before
    assert list(saved.parent.iterdir()) == [saved]


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda t: "", "empty"),
        (lambda t: t[: len(t) // 2], "not valid JSON"),
        (lambda t: "\n".join(t.splitlines()[:-1]), "end marker is missing"),
        (lambda t: "\n".join([*t.splitlines()[:2], *t.splitlines()[3:]]), "does not match"),
        (lambda t: "\n".join(t.splitlines()[1:]), "not a trace header"),
        (lambda t: t.replace('"hollowtrace_trace": 1', '"hollowtrace_trace": 9'), "format 1 only"),
        (lambda t: t.replace('"event":"stage"', '"event":"other"'), "no known event type"),
        (lambda t: t.replace('"call_id":"c1",', "", 1), "needs a call_id"),
        (lambda t: t + '{"event":"request","value":{}}\n', "after the end marker"),
        (lambda t: "[" * 100_000, "not valid JSON"),
    ],
)
def test_damaged_files_are_refused_without_quoting_them(
    saved: Path, damage: object, message: str
) -> None:
    saved.write_text(damage(saved.read_text("utf-8")), "utf-8")  # type: ignore[operator]
    with pytest.raises(TraceError, match=message) as caught:
        read_trace(saved)
    assert SECRET not in str(caught.value)
    assert caught.value.__cause__ is None


def test_a_cut_off_tool_output_is_a_loss_and_not_a_corrupt_file(tmp_path: Path) -> None:
    recorder = ContextRecorder()
    raw = {"rows": [{"id": n} for n in range(9)]}
    recorder.tool_result("c1", raw, tool="t")
    recorder.request(chat(("c1", json.dumps(raw)[:40])))
    path = recorder.save(tmp_path / "cut.jsonl", include_raw_values=True)
    assert check_events(read_trace(path)).exit_code == 1


def test_missing_and_binary_files(tmp_path: Path) -> None:
    with pytest.raises(TraceError, match="does not exist"):
        read_trace(tmp_path / "nope.jsonl")
    (tmp_path / "bin").write_bytes(b"\xff\xfe\x00")
    with pytest.raises(TraceError, match="not UTF-8"):
        read_trace(tmp_path / "bin")
