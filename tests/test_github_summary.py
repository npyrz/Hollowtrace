"""What reaches the page of a GitHub Actions run, which anyone may be able to read."""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest

from hollowtrace import ContextPolicy, ContextRecorder, Report, check_memory
from hollowtrace.cli import main
from hollowtrace.contextloss import Allow
from hollowtrace.demo.stores import ForgettingStore, LeakyStore
from hollowtrace.github import MOST_ROWS, annotation, summary, write_summary
from hollowtrace.report import Finding, Problem
from tests.helpers import chat, compare_once

S = "SENTINEL"
AGENT = """
import json

def run(recorder):
    rows = [{"order_id": f"SENTINEL-{n}", "note": "SENTINEL"} for n in range(5)]
    with recorder.trace("SENTINEL-customer"):
        recorder.tool_result("SENTINEL-call", rows, tool="list_orders")
        recorder.request({"tool_outputs": [
            {"call_id": "SENTINEL-call", "content": json.dumps(rows[:KEPT])}
        ]})
"""


@pytest.fixture
def page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The files and variables that GitHub gives a step."""
    file = tmp_path / "summary.md"
    file.touch()
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(file))
    monkeypatch.setenv("GITHUB_WORKSPACE", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    return file


def agent(folder: Path, kept: int) -> str:
    folder.mkdir(exist_ok=True)
    (folder / "agent_check.py").write_text(AGENT.replace("KEPT", str(kept)), "utf-8")
    return f"{folder.name}/agent_check.py:run"


class TestCommandLine:
    @pytest.mark.parametrize("extra", [[], ["--json"], ["--show-keys"], ["--key", "$=order_id"]])
    def test_a_loss_is_shown_without_values(
        self, page: Path, capsys: pytest.CaptureFixture[str], extra: list[str]
    ) -> None:
        target = agent(page.parent / "checks", kept=2)
        assert main(["contextloss", target, "--github-summary", *extra]) == 1
        written = page.read_text("utf-8")
        printed = capsys.readouterr()
        [command] = [line for line in printed.err.splitlines() if line.startswith("::")]
        assert "### ContextLoss: 1 violation\n" in written
        assert "3 of 5 records never reached the model request" in written
        assert "<code>list_orders</code>" in written
        assert command == (
            "::error file=checks/agent_check.py,title=Hollowtrace%2C ContextLoss%3A 1 violation::"
            "missing-record: 3 of 5 records never reached the model request"
        )
        assert S not in written + command
        if "--json" in extra:
            assert json.loads(printed.out)["exit_code"] == 1

    def test_a_clean_run_is_one_line_and_no_annotation(
        self, page: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["contextloss", agent(page.parent / "c", kept=5), "--github-summary"]) == 0
        assert page.read_text("utf-8").startswith("### ContextLoss: clean\n")
        assert "<table>" not in page.read_text("utf-8")
        assert "::" not in capsys.readouterr().err

    def test_nothing_is_written_unasked(
        self, page: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["contextloss", agent(page.parent / "c", kept=2)]) == 1
        assert page.read_text("utf-8") == ""
        assert "::error" not in capsys.readouterr().err

    def test_outside_of_github(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
        monkeypatch.chdir(tmp_path)
        assert main(["contextloss", agent(tmp_path / "c", kept=5), "--github-summary"]) == 0
        assert "no effect outside of GitHub Actions" in capsys.readouterr().err

    def test_a_summary_that_cannot_be_written_keeps_the_result(
        self, page: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(page.parent))
        assert main(["contextloss", agent(page.parent / "c", kept=2), "--github-summary"]) == 1
        error = capsys.readouterr().err
        assert "was not written" in error
        assert "::error" in error

    def test_text_from_the_command_line_is_not_repeated(self, page: Path) -> None:
        target = agent(page.parent / "c", kept=5)
        command = ["contextloss", target, "--allow", f"orders[id={S}", "--github-summary"]
        assert main(command) == 2
        written = page.read_text("utf-8")
        assert "invalid-policy" in written
        assert S not in written

    def test_an_exception_in_the_function_is_located_but_not_quoted(
        self, page: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        (page.parent / "raises_check.py").write_text(
            f"def run(recorder):\n    raise RuntimeError('{S}')\n", "utf-8"
        )
        assert main(["contextloss", "raises_check.py:run", "--github-summary"]) == 2
        written = page.read_text("utf-8")
        assert "RuntimeError at raises_check.py:2" in written
        assert S not in written + capsys.readouterr().err

    def test_every_check_of_a_step_is_added(self, page: Path) -> None:
        for kept in (5, 2):
            main(["contextloss", agent(page.parent / f"kept{kept}", kept=kept), "--github-summary"])
        assert re.findall("^### .*", page.read_text("utf-8"), re.MULTILINE) == [
            "### ContextLoss: clean",
            "### ContextLoss: 1 violation",
        ]


class TestContent:
    def test_ghostmemory(self) -> None:
        text = summary(check_memory(LeakyStore))
        assert "### GhostMemory: 3 violations" in text
        assert "<code>backup-restore</code><br><code>restore the old backup</code>" in text
        assert "HT-" not in text
        assert summary(check_memory(ForgettingStore)).startswith("### GhostMemory: clean")

    def test_violations_and_errors_together(self) -> None:
        report = Report("contextloss", "t", (Finding("a", "b", "c"),), (Problem("d", "e", "f"),))
        assert summary(report).startswith("### ContextLoss: 1 violation, incomplete with 1 error\n")

    @pytest.mark.parametrize(
        ("raw", "sent"),
        [
            ({"a": S}, {"a": S + "x"}),
            ({"a": S}, json.dumps({"a": S})[:-4]),
            ({"a": S}, f"prose about {S}"),
            ({f"{S}@example.com": 1}, {}),
            ({f"{S}_12345": {"a": S}}, {f"{S}_12345": {}}),
            ([{"name": S}, {"name": S + "2"}], [{"name": S + "9"}]),
        ],
    )
    def test_no_values_in_any_kind_of_finding(self, raw: Any, sent: Any) -> None:
        report = compare_once(raw, sent)
        assert not report.ok
        assert S not in summary(report) + str(annotation(report))

    def test_a_swapped_result_does_not_name_the_other_call(self) -> None:
        recorder = ContextRecorder()
        for call_id, value in ((f"{S}-a", [1, 2]), (f"{S}-b", [3, 4])):
            recorder.tool_result(call_id, value, tool="t")
        recorder.request(chat((f"{S}-a", "[3, 4]"), (f"{S}-b", "[1, 2]")))
        report = recorder.check()
        assert {f.code for f in report.findings} == {"wrong-result"}
        assert S not in summary(report) + str(annotation(report))

    def test_errors_say_nothing_of_what_was_raised_or_named(self, tmp_path: Path) -> None:
        def refuse(_: Any) -> Any:
            raise RuntimeError(S)

        recorder = ContextRecorder(to_json=refuse)
        recorder.tool_result("c1", {"a": object()}, tool="t")
        recorder.request(f'{{"messages": "{S}')

        class Broken(LeakyStore):
            def add(self, memory_id: str, text: str) -> None:
                raise RuntimeError(S)

        taken = tmp_path / S
        taken.mkdir()
        for report, code in (
            (recorder.check(), "capture-unavailable"),
            (check_memory(Broken), "adapter-error"),
            (check_memory(LeakyStore, work_dir=taken), "workspace-error"),
        ):
            assert code in {e.code for e in report.errors}
            assert S not in summary(report) + str(annotation(report))

    def test_an_allowed_difference_is_counted_but_its_rule_is_not_quoted(self) -> None:
        rule = Allow(f"$[id={S}]", code="missing-record", reason=f"for {S}")
        report = compare_once([{"id": S}, {"id": "2"}], [{"id": "2"}], ContextPolicy(allow=[rule]))
        assert report.ok
        assert "1 difference allowed by the policy" in summary(report)
        assert S not in summary(report)

    def test_names_cannot_break_out_of_the_page_or_the_command(self) -> None:
        nasty = "<img src=x>\n\n## a|b `c` ::warning::x\r%0A"
        report = Report(
            "contextloss",
            f"{nasty}.py:run",
            (Finding("code", nasty, nasty, where={"tool": nasty, "path": "$[*]"}),),
        )
        text = summary(report)
        assert "<img" not in text
        assert "## a" not in [line[:4] for line in text.splitlines()]
        table = text[text.index("<table>") : text.index("</table>")]
        assert "\n\n" not in table  # an empty line would switch back to Markdown
        command = str(annotation(report))
        assert len(command.splitlines()) == 1
        assert "%250A" in command

    def test_the_table_is_well_formed(self) -> None:
        open_tags: list[str] = []

        class Checks(HTMLParser):
            def handle_starttag(self, tag: str, attrs: Any) -> None:
                if tag != "br":
                    open_tags.append(tag)

            def handle_endtag(self, tag: str) -> None:
                assert open_tags.pop() == tag

        Checks().feed(summary(check_memory(LeakyStore)))
        assert not open_tags

    def test_a_long_list_is_cut_and_says_so(self) -> None:
        many = tuple(Finding(f"code-{n}", "x" * 5000, "f") for n in range(MOST_ROWS + 7))
        report = Report("contextloss", "t", many)
        assert "7 more in the log." in summary(report)
        assert len(summary(report)) < 100_000
        assert str(annotation(report)).endswith("%0Aand 47 more")

    def test_a_file_outside_of_the_repository_is_not_linked(self, page: Path) -> None:
        del page
        report = Report("contextloss", f"{__file__}:run", errors=(Problem("a", "b", "c"),))
        assert "file=" not in str(annotation(report))


def test_the_function_for_scripts(page: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = ContextRecorder()
    recorder.tool_result("c1", [1, 2], tool="t")
    recorder.request(chat(("c1", "[1]")))
    assert write_summary(recorder.check())
    assert "missing-record" in page.read_text("utf-8")
    monkeypatch.delenv("GITHUB_STEP_SUMMARY")
    assert not write_summary(recorder.check())


@pytest.mark.parametrize("asked", [True, False])
def test_the_pytest_fixture(
    pytester: pytest.Pytester, page: Path, monkeypatch: pytest.MonkeyPatch, asked: bool
) -> None:
    monkeypatch.chdir(pytester.path)
    pytester.makepyfile(
        """
        import json
        import pytest

        @pytest.mark.parametrize("customer", ["SENTINEL"])
        @pytest.mark.parametrize("kept", [1, 2])
        def test_orders(context_recorder, customer, kept):
            context_recorder.tool_result("c1", [customer, customer], tool="orders")
            content = json.dumps([customer, customer][:kept])
            context_recorder.request({"tool_outputs": [{"call_id": "c1", "content": content}]})
        """
    )
    options = ["--hollowtrace-github-summary"] if asked else []
    pytester.runpytest_subprocess(*options).assert_outcomes(passed=1, failed=1)
    written = page.read_text("utf-8")
    assert written.count("### ") == asked
    if asked:
        assert "::test_orders</code>" in written
        assert S not in written
