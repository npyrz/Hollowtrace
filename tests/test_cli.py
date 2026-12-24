"""The command line as users and CI run it: real subprocesses, exit codes and streams."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from hollowtrace import ContextPolicy, ContextRecorder
from hollowtrace.demo import orders

ROOT = Path(__file__).resolve().parent.parent
SECRET = "SENTINEL-91c2"

AGENT = """
import json

ROWS = {"orders": [{"order_id": n, "note": "SENTINEL-91c2"} for n in range(5)]}

def request(content, *extra):
    return {"messages": [{"role": "tool", "tool_call_id": "c1", "content": content}, *extra]}

def clean(recorder):
    print("chatty agent")
    recorder.tool_result("c1", ROWS, tool="list_orders")
    recorder.request(request(json.dumps(ROWS)))

def broken(recorder):
    recorder.tool_result("c1", ROWS, tool="list_orders")
    recorder.request(request(json.dumps({"orders": ROWS["orders"][:3]})))

async def asynchronous(recorder):
    broken(recorder)

def incomplete(recorder):
    recorder.tool_result("c1", ROWS, tool="list_orders")

def both(recorder):
    recorder.tool_result("c1", ROWS, tool="list_orders")
    extra = {"role": "tool", "tool_call_id": "c9", "content": "{}"}
    recorder.request(request(json.dumps({"orders": ROWS["orders"][:3]}), extra))

def crashes(recorder):
    broken(recorder)
    raise RuntimeError("failed on SENTINEL-91c2")

def exits(recorder):
    raise SystemExit(0)

not_callable = 3
"""


def hollowtrace(
    *arguments: str | Path, cwd: Path | None = None, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "hollowtrace", *map(str, arguments)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=cwd,
        env={**os.environ, "PYTHONPATH": str(ROOT), "PYTHONIOENCODING": "utf-8", **(env or {})},
        check=False,
        timeout=60,
    )


@pytest.fixture
def agent(tmp_path: Path) -> Path:
    path = tmp_path / "agent.py"
    path.write_text(textwrap.dedent(AGENT), "utf-8")
    return path


class TestContextLoss:
    @pytest.mark.parametrize(
        ("function", "exit_code", "findings", "errors"),
        [
            ("clean", 0, [], []),
            ("broken", 1, ["missing-record"], []),
            ("asynchronous", 1, ["missing-record"], []),
            ("incomplete", 2, [], ["not-delivered"]),
            ("both", 2, ["missing-record"], ["uncaptured-result"]),
            ("crashes", 2, ["missing-record"], ["target-error"]),
            ("exits", 2, [], ["target-error", "nothing-compared"]),
            ("absent", 2, [], ["invalid-target"]),
            ("not_callable", 2, [], ["invalid-target"]),
        ],
    )
    def test_exit_codes_and_json(
        self, agent: Path, function: str, exit_code: int, findings: list[str], errors: list[str]
    ) -> None:
        done = hollowtrace("contextloss", f"{agent}:{function}", "--json")
        report = json.loads(done.stdout)
        assert done.returncode == report["exit_code"] == exit_code
        assert [f["code"] for f in report["findings"]] == findings
        assert [e["code"] for e in report["errors"]] == errors
        assert SECRET not in done.stdout + done.stderr

    @pytest.mark.parametrize("command", ["contextloss", "ghostmemory"])
    def test_a_file_without_a_function_gets_a_usable_hint(self, agent: Path, command: str) -> None:
        done = hollowtrace(command, "agent.py", cwd=agent.parent)
        assert done.returncode == 2
        assert "name a function, for example agent.py:run" in done.stdout

    def test_output_of_the_agent_goes_to_stderr(self, agent: Path) -> None:
        done = hollowtrace("contextloss", f"{agent}:clean", "--json")
        json.loads(done.stdout)
        assert "chatty agent" in done.stderr

    def test_terminal_output_names_the_problem(self, agent: Path) -> None:
        done = hollowtrace("contextloss", f"{agent}:broken")
        assert done.returncode == 1
        for text in ("2 of 5 records", "$.orders[*]", "list_orders (c1)", "positions 3–4", "fix"):
            assert text in done.stdout
        assert "\x1b[" not in done.stdout
        assert "order_id 3–4" in hollowtrace("contextloss", f"{agent}:broken", "--show-keys").stdout

    def test_debug_shows_the_traceback_on_stderr_only(self, agent: Path) -> None:
        done = hollowtrace("contextloss", f"{agent}:crashes", "--json", "--debug")
        assert "Traceback" in done.stderr
        assert SECRET in done.stderr
        assert SECRET not in done.stdout

    def test_the_cli_agrees_with_the_api(self, tmp_path: Path) -> None:
        recorder = ContextRecorder()
        orders.run_agent(recorder, limited=True)
        trace = recorder.save(tmp_path / "t.jsonl", include_raw_values=True)
        done = hollowtrace("contextloss", trace, "--json", "--key", "orders=order_id")
        policy = ContextPolicy(keys={"orders": "order_id"})
        assert json.loads(done.stdout) == recorder.check(policy, target=str(trace)).to_dict()

    def test_a_corrupt_trace_is_invalid_input(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.jsonl"
        path.write_text(f'{{"hollowtrace_trace": 1}}\n{{"event": "{SECRET}', "utf-8")
        done = hollowtrace("contextloss", path, "--json")
        assert done.returncode == 2
        assert [e["code"] for e in json.loads(done.stdout)["errors"]] == ["invalid-trace"]
        assert SECRET not in done.stdout + done.stderr

    def test_one_saved_pair(self, tmp_path: Path) -> None:
        rows = {"orders": [{"order_id": n} for n in range(5)]}
        (tmp_path / "result.json").write_text(json.dumps(rows), "utf-8")
        for kept, exit_code in ((5, 0), (4, 1)):
            body = orders.build_request({"orders": rows["orders"][:kept]})
            (tmp_path / "request.json").write_text(json.dumps(body), "utf-8")
            pair = ("--result", "result.json", "--request", "request.json")
            assert hollowtrace("contextloss", *pair, cwd=tmp_path).returncode == exit_code

    @pytest.mark.parametrize(
        "arguments",
        [
            (),
            ("--result", "x.json"),
            ("t.jsonl", "--result", "x.json", "--request", "y.json"),
            ("t.jsonl", "--key", "orders"),
            ("t.jsonl", "--allow", "orders[*"),
            ("t.jsonl", "--config", "missing.toml"),
            ("missing.jsonl",),
            ("missing.py:run",),
        ],
    )
    def test_invalid_input_exits_2_with_a_report(
        self, arguments: tuple[str, ...], tmp_path: Path
    ) -> None:
        done = hollowtrace("contextloss", *arguments, "--json", cwd=tmp_path)
        assert done.returncode == 2
        assert json.loads(done.stdout)["status"] == "incomplete"
        assert "Traceback" not in done.stderr

    def test_a_config_file_and_flags_combine(self, agent: Path, tmp_path: Path) -> None:
        config = tmp_path / "hollowtrace.toml"
        config.write_text(
            """
            [contextloss.keys]
            "orders" = "order_id"

            [[contextloss.allow]]
            code = "missing-record"
            path = "orders[*]"
            limit = 2
            reason = "page size"
            """,
            "utf-8",
        )
        done = hollowtrace("contextloss", f"{agent}:broken", "--config", config, "--json")
        report = json.loads(done.stdout)
        assert (done.returncode, len(report["suppressed"])) == (0, 1)
        assert report["suppressed"][0]["reason"] == "page size"
        assert (
            "page size" in hollowtrace("contextloss", f"{agent}:broken", "--config", config).stdout
        )

    @pytest.mark.parametrize(
        "text",
        [
            "not toml [",
            "[contextloss]\nunknown = 1",
            "[contextloss]\nhistory = 'always'",
            "[contextloss]\nignore_uncaptured = 'yes'",
            "[contextloss.keys]\norders = 3",
            "[[contextloss.allow]]\npath = 'a'",
            "[[contextloss.allow]]\npath = 'a'\nreason = ' '",
            "[[contextloss.allow]]\npath = '$'\nreason = 'x'",
            "[[contextloss.allow]]\npath = 'a[*]'\ncode = 'missing-record'\nreason = 'x'",
            "[[contextloss.allow]]\npath = 'a'\ncode = 'changed-value'\nreason = 'x'",
            "[[contextloss.allow]]\npath = 'a'\ncode = 'broken-json'\nreason = 'x'",
            "[[contextloss.allow]]\npath = 'a'\nreason = 'x'\nlimit = 0",
        ],
    )
    def test_broad_or_malformed_policies_are_refused(
        self, text: str, agent: Path, tmp_path: Path
    ) -> None:
        (tmp_path / "p.toml").write_text(text, "utf-8")
        done = hollowtrace(
            "contextloss", f"{agent}:clean", "--config", tmp_path / "p.toml", "--json"
        )
        assert done.returncode == 2
        assert json.loads(done.stdout)["errors"][0]["code"] == "invalid-policy"


class TestGhostMemory:
    def test_broken_clean_and_inconclusive_stores(self, tmp_path: Path) -> None:
        for name, exit_code in (("LeakyStore", 1), ("ForgettingStore", 0)):
            done = hollowtrace("ghostmemory", f"hollowtrace.demo.stores:{name}", "--json")
            assert (done.returncode, json.loads(done.stdout)["exit_code"]) == (exit_code, exit_code)
        (tmp_path / "blind.py").write_text(
            "from hollowtrace.demo.stores import LeakyStore\n"
            "class Blind(LeakyStore):\n"
            "    def search(self, query):\n"
            "        print('searching')\n"
            "        return []\n",
            "utf-8",
        )
        done = hollowtrace("ghostmemory", tmp_path / "blind.py:Blind", "--json")
        assert done.returncode == 2
        assert {e["code"] for e in json.loads(done.stdout)["errors"]} == {"probe-ineffective"}
        assert "searching" in done.stderr

    def test_terminal_output_shows_when_it_came_back(self) -> None:
        done = hollowtrace("ghostmemory", "hollowtrace.demo.stores:LeakyStore")
        assert done.returncode == 1
        for text in ("restore the old backup", "came back", "never left", "deletion record"):
            assert text in done.stdout

    def test_one_scenario_and_kept_files(self, tmp_path: Path) -> None:
        done = hollowtrace(
            "ghostmemory",
            "hollowtrace.demo.stores:ForgettingStore",
            "--scenario",
            "backup-restore",
            "--work-dir",
            tmp_path / "run",
            "--keep-files",
        )
        assert done.returncode == 0
        assert str(tmp_path / "run") in done.stderr
        assert [p.name for p in (tmp_path / "run").iterdir() if p.is_dir()] == ["backup-restore"]

    def test_an_existing_work_dir_is_refused(self, tmp_path: Path) -> None:
        (tmp_path / "mine.txt").write_text("keep me")
        done = hollowtrace(
            "ghostmemory", "hollowtrace.demo.stores:LeakyStore", "--work-dir", tmp_path
        )
        assert done.returncode == 2
        assert (tmp_path / "mine.txt").read_text() == "keep me"

    @pytest.mark.parametrize("target", ["nope", "nope.py:x", "no_such_module:x", "json:nope"])
    def test_targets_that_cannot_be_loaded(self, target: str, tmp_path: Path) -> None:
        done = hollowtrace("ghostmemory", target, "--json", cwd=tmp_path)
        assert done.returncode == 2
        assert json.loads(done.stdout)["errors"][0]["code"] == "invalid-target"


class TestDemo:
    def test_the_demo_succeeds_and_shows_both_failures(self) -> None:
        done = hollowtrace("demo")
        assert done.returncode == 0, done.stdout + done.stderr
        assert done.stderr == ""
        for text in (
            "60 of 100 records never reached the model request",
            "including 87",
            "60 lost here",
            "came back",
            "100 of 100 orders arrive",
            "Still gone after 2 restores",
            "Every failure was found and every fix holds",
            "python -m hollowtrace contextloss --help",
        ):
            assert text in done.stdout

    def test_json_holds_the_real_reports(self) -> None:
        body = json.loads(hollowtrace("demo", "--json").stdout)
        assert body["demo_succeeded"] is True
        runs = {run["name"]: run["report"] for run in body["runs"]}
        assert {name: report["exit_code"] for name, report in runs.items()} == {
            "contextloss/broken": 1,
            "contextloss/fixed": 0,
            "ghostmemory/broken": 1,
            "ghostmemory/fixed": 0,
        }
        assert runs["contextloss/broken"]["findings"][0]["count"] == 60

    def test_one_part_only(self) -> None:
        done = hollowtrace("demo", "ghostmemory")
        assert done.returncode == 0
        assert "ContextLoss" not in done.stdout

    @pytest.mark.parametrize(
        ("target", "replacement"),
        [
            ("hollowtrace.demo.orders.ROW_LIMIT", 100),
            ("hollowtrace.demo.orders.ROW_LIMIT", 41),
            ("hollowtrace.demo.tour.LeakyStore", "ForgettingStore"),
            ("hollowtrace.demo.tour.ForgettingStore", "LeakyStore"),
        ],
    )
    def test_the_demo_fails_when_it_does_not_see_what_it_should(
        self,
        target: str,
        replacement: Any,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        from hollowtrace.cli import main
        from hollowtrace.demo import stores

        value = getattr(stores, replacement) if isinstance(replacement, str) else replacement
        monkeypatch.setattr(target, value)
        assert main(["demo"]) == 2
        assert "did not observe" in capsys.readouterr().out


class TestTerminal:
    def test_no_color_beats_force_color(self) -> None:
        plain = hollowtrace("demo", env={"NO_COLOR": "1", "FORCE_COLOR": "1"})
        forced = hollowtrace("demo", env={"NO_COLOR": "", "FORCE_COLOR": "1"})
        assert "\x1b[" not in plain.stdout
        assert "\x1b[31m" in forced.stdout

    def test_ascii_output_for_limited_encodings(self) -> None:
        done = hollowtrace("demo", env={"PYTHONIOENCODING": "ascii"})
        assert done.returncode == 0
        assert done.stdout.isascii()

    def test_narrow_terminals_wrap(self, agent: Path) -> None:
        done = hollowtrace("contextloss", f"{agent}:broken", env={"COLUMNS": "60"})
        prose = [line for line in done.stdout.splitlines() if line.startswith("    ")]
        assert max(map(len, prose)) <= 60


@pytest.mark.parametrize("command", ["contextloss", "ghostmemory", "demo"])
def test_help_explains_exit_codes(command: str) -> None:
    done = hollowtrace(command, "--help")
    assert done.returncode == 0
    assert "exit codes" in done.stdout


def test_no_command_and_unknown_commands_exit_2() -> None:
    assert hollowtrace().returncode == 2
    assert hollowtrace("nope").returncode == 2


def test_an_internal_error_is_never_reported_as_a_violation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from hollowtrace import cli

    def explode(*_: Any, **__: Any) -> None:
        raise RuntimeError(SECRET)

    monkeypatch.setattr(cli, "check_memory", explode)
    assert cli.main(["ghostmemory", "hollowtrace.demo.stores:LeakyStore"]) == 2
    printed = capsys.readouterr()
    assert "internal error (RuntimeError)" in printed.err
    assert SECRET not in printed.out + printed.err


def test_version() -> None:
    from hollowtrace import __version__

    assert hollowtrace("--version").stdout.strip() == f"hollowtrace {__version__}"


def test_a_saved_pair_without_call_ids_is_matched_by_the_name_in_the_request(
    tmp_path: Path,
) -> None:
    sent = {"role": "tool", "tool_name": "list_orders", "content": "[1]"}
    (tmp_path / "result.json").write_text("[1, 2]", encoding="utf-8")
    (tmp_path / "request.json").write_text(json.dumps({"messages": [sent]}), encoding="utf-8")
    pair = ("--result", "result.json", "--request", "request.json")
    done = hollowtrace("contextloss", *pair, "--json", cwd=tmp_path)
    assert done.returncode == 1
    [finding] = json.loads(done.stdout)["findings"]
    assert (finding["code"], finding["where"]["tool"]) == ("missing-record", "list_orders")
