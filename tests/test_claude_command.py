"""``hollowtrace claude``, with a stand-in for Claude Code and a real MCP server in between."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, NamedTuple

import pytest

ROOT = Path(__file__).resolve().parent.parent

# The question is a list of tools to call. CLAUDE_MODE says what goes wrong.
CLAUDE = """
import json, os, subprocess, sys, time
from pathlib import Path

MODE = os.environ.get("CLAUDE_MODE", "").split()
options = sys.argv[1:]
value = lambda name: options[options.index(name) + 1]
question = sys.stdin.read()
Path("seen.json").write_text(json.dumps({"options": options, "question": question}))
if "error" in MODE:
    print(json.dumps({"is_error": True, "result": "Not logged in"}))
    sys.exit(1)
[(name, server)] = json.loads(Path(value("--mcp-config")).read_text())["mcpServers"].items()
folder = Path(os.environ["OTEL_LOG_RAW_API_BODIES"].removeprefix("file:"))
folder.mkdir()
process = subprocess.Popen(
    [server["command"], *server["args"]], stdin=subprocess.PIPE, stdout=subprocess.PIPE
)

def send(**message):
    process.stdin.write(json.dumps({"jsonrpc": "2.0", **message}).encode() + b"\\n")
    process.stdin.flush()

def ask(number, method, **params):
    send(id=number, method=method, params=params)
    while (answer := json.loads(process.stdout.readline())).get("id") != number:
        pass
    return answer

ask("probe", "server/discover")
ask(0, "initialize", protocolVersion="2025-11-25", capabilities={})
send(method="notifications/initialized")

exchanges, denials = [], []
messages = [{"role": "user", "content": question}]

def exchange(content):
    exchanges.append(({"messages": list(messages)}, {"role": "assistant", "content": content}))
    messages.append({"role": "assistant", "content": content})

if "talk" not in MODE:
    tools = [f"mcp__{name}__{tool}" for tool in question.split()]
    calls = [
        {"type": "tool_use", "id": f"toolu_{n}", "name": tool, "input": {"n": n}}
        for n, tool in enumerate(tools)
    ]
    exchange(calls)
    outputs = []
    for n, call in enumerate(calls):
        output = {"type": "tool_result", "tool_use_id": call["id"]}
        outputs.append(output)
        if call["name"] not in value("--allowedTools").split(","):
            denials.append({"tool_name": call["name"], "tool_use_id": call["id"]})
            output |= {"content": "you haven't granted it yet", "is_error": True}
            continue
        meta = {} if "old" in MODE else {"_meta": {"claudecode/toolUseId": call["id"]}}
        tool = call["name"].split("__")[2]
        answer = ask(n + 1, "tools/call", name=tool, arguments=call["input"], **meta)
        result = answer.get("result") or {"content": [{"type": "text", "text": "failed"}]}
        output["content"] = result["content"]
        if "structuredContent" in result:
            output["content"] = json.dumps(result["structuredContent"])
        if "preview" in MODE:
            output["content"] = "Output too large. Saved to a file. Preview: [{"
    messages.append({"role": "user", "content": outputs})
exchange([{"type": "text", "text": "Done."}])

process.stdin.close()
process.wait(20)
if "silent" not in MODE:
    with (folder / "index.jsonl").open("w") as index:
        for n, bodies in enumerate(exchanges):
            entry = {}
            for kind, body in zip(("request", "response"), bodies):
                entry[f"{kind}_file"] = str(folder / f"{n}.{kind}.json")
                (folder / f"{n}.{kind}.json").write_text(json.dumps(body))
            index.write(json.dumps(entry) + "\\n")
print(json.dumps({"is_error": False, "result": "There are 3.", "permission_denials": denials}))
"""

SERVER = """
import json, os, sys, time
from pathlib import Path

with Path("started.jsonl").open("a") as file:
    file.write(json.dumps({"args": sys.argv[1:], "key": os.environ.get("KEY"), "pid": os.getpid(),
                           "project": os.environ.get("CLAUDE_PROJECT_DIR")}) + "\\n")
ROWS = [{"order_id": n, "status": "open"} for n in range(3)]
text = lambda *values: [{"type": "text", "text": v} for v in values]
RESULTS = {
    "json": {"content": text(json.dumps(ROWS))},
    "prose": {"content": text("Three orders.", "None of them is late.")},
    "blocks": {"content": text(*map(json.dumps, ROWS))},
    "both": {"content": text(json.dumps(ROWS)), "structuredContent": {"result": ROWS}},
    "short": {"content": text("3 orders"), "structuredContent": {"orders": ROWS}},
    "image": {"content": [{"type": "image", "data": "", "mimeType": "image/png"}]},
    "nothing": {"content": []},
    "failing": {"content": text("no database"), "isError": True},
    "broken": None,
}
if "silent" in sys.argv:
    time.sleep(60)
for line in sys.stdin:
    message = json.loads(line)
    if "id" not in message:
        continue
    method, answer = message["method"], {"result": {}}
    if method == "tools/list":
        # In two pages, after a message that nobody asked for.
        print(json.dumps({"jsonrpc": "2.0", "method": "notifications/message"}), flush=True)
        names, page = [*RESULTS, "hang"], message["params"].get("cursor")
        names = names[4:] if page else names[:4]
        hint = {} if "unmarked" in sys.argv else {"annotations": {"readOnlyHint": True}}
        answer = {"result": {"tools": [{"name": name, **hint} for name in names]}}
        if not page:
            answer["result"]["nextCursor"] = "2"
    elif method == "tools/call" and message["params"]["name"] == "hang":
        time.sleep(60)
    elif method == "tools/call":
        result = RESULTS[message["params"]["name"]]
        answer = {"result": result} if result else {"error": {"code": -1, "message": "no"}}
    elif method == "server/discover":
        answer = {"error": {"code": -32601, "message": "unknown"}}
    print(json.dumps({"jsonrpc": "2.0", "id": message["id"], **answer}), flush=True)
if "stubborn" in sys.argv:
    time.sleep(60)
"""


class Done(NamedTuple):
    code: int
    report: dict[str, Any]
    stderr: str

    @property
    def problems(self) -> list[str]:
        return [error["code"] for error in self.report["errors"]]

    @property
    def statuses(self) -> list[str]:
        return [call["status"] for call in self.report["details"]["calls"]]


class Project:
    """A folder with an MCP server, and a PATH where the stand-in is called claude."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder / "project"
        self.temporary = folder / "temporary"
        self.home = folder / "home"
        programs = folder / "bin"
        for new in (self.folder, self.temporary, self.home, programs):
            new.mkdir()
        self.server = self.folder / "server.py"
        self.server.write_text(SERVER, encoding="utf-8")
        script = programs / "stand_in.py"
        script.write_text(CLAUDE, encoding="utf-8")
        if os.name == "nt":
            (programs / "claude.cmd").write_text(f'@"{sys.executable}" "{script}" %*\n')
        else:
            command = programs / "claude"
            command.write_text(f'#!/bin/sh\n"{sys.executable}" "{script}" "$@"\n')
            command.chmod(0o755)
        self.environment = os.environ | {
            "PATH": f"{programs}{os.pathsep}{os.environ['PATH']}",
            "PYTHONPATH": str(ROOT),
            "CLAUDE_CONFIG_DIR": str(self.home),
            **dict.fromkeys(("TMPDIR", "TEMP", "TMP"), str(self.temporary)),
        }

    def run(self, *arguments: str, **environment: str) -> Done:
        done = subprocess.run(
            [sys.executable, "-m", "hollowtrace", "claude", *arguments],
            cwd=self.folder,
            env=self.environment | environment,
            capture_output=True,
            encoding="utf-8",
            timeout=100,
            check=False,
        )
        assert not list(self.temporary.iterdir()), "the conversation was not deleted"
        return Done(done.returncode, json.loads(done.stdout), done.stderr)

    def ask(self, tools: str, *options: str, server: tuple[str, ...] = (), mode: str = "") -> Done:
        command = [sys.executable, str(self.server), *server]
        return self.run(tools, "--json", *options, "--", *command, CLAUDE_MODE=mode)

    def configure(self, file: str, settings: Any) -> None:
        folder = self.folder if file == ".mcp.json" else self.home
        (folder / file).write_text(json.dumps(settings), encoding="utf-8")

    def entry(self, *arguments: str, **more: Any) -> dict[str, Any]:
        return {"command": sys.executable, "args": [str(self.server), *arguments], **more}

    def starts(self) -> list[dict[str, Any]]:
        lines = (self.folder / "started.jsonl").read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines]

    def seen(self) -> dict[str, Any]:
        found: dict[str, Any] = json.loads((self.folder / "seen.json").read_text())
        return found


@pytest.fixture
def project(tmp_path: Path) -> Project:
    return Project(tmp_path)


def is_running(pid: int) -> bool:
    if os.name == "nt":
        query = ["tasklist", "/FI", f"PID eq {pid}", "/NH"]
        return str(pid) in subprocess.run(query, capture_output=True, text=True, check=True).stdout
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def assert_all_ended(project: Project) -> None:
    pids = [start["pid"] for start in project.starts()]
    deadline = time.monotonic() + 10
    while any(map(is_running, pids)):
        assert time.monotonic() < deadline, "a server is still running"
        time.sleep(0.2)


def test_every_shape_of_an_intact_result_is_clean(project: Project) -> None:
    done = project.ask("json prose blocks both")
    assert (done.code, done.report["status"]) == (0, "clean")
    assert done.report["details"]["comparisons"] == 4
    assert "Claude answered: There are 3." in done.stderr
    assert "a text that says something else" not in done.stderr
    assert_all_ended(project)


def test_a_preview_is_a_loss(project: Project) -> None:
    done = project.ask("json", mode="preview")
    fixes = {finding["code"]: finding["fix"] for finding in done.report["findings"]}
    assert (done.code, fixes.keys()) == (1, {"broken-json", "missing-record"})
    assert "preview" in fixes["broken-json"]


def test_a_text_that_the_model_never_gets_is_mentioned(project: Project) -> None:
    done = project.ask("short")
    assert done.code == 0
    assert "short returned structured data and a text that says something else" in done.stderr


@pytest.mark.parametrize("tool", ["image", "nothing"])
def test_what_cannot_be_compared_is_incomplete(project: Project, tool: str) -> None:
    done = project.ask(f"json {tool}")
    assert (done.code, done.problems) == (2, ["capture-unavailable"])


@pytest.mark.parametrize("tool", ["failing", "broken"])
def test_a_tool_error_is_not_a_loss(project: Project, tool: str) -> None:
    done = project.ask(f"json {tool}")
    assert (done.code, sorted(done.statuses)) == (0, ["failed", "intact"])
    assert project.ask(tool).problems == ["nothing-compared"]


def test_without_a_tool_call_the_run_is_incomplete(project: Project) -> None:
    done = project.ask("json", mode="talk")
    assert (done.code, done.problems) == (2, ["nothing-compared"])


def test_a_tool_that_was_not_named_is_denied(project: Project) -> None:
    done = project.ask("json prose", "--tool", "json")
    assert done.code == 0
    assert "Allow it with --tool prose" in done.stderr


def test_unmarked_tools_need_a_name(project: Project) -> None:
    done = project.ask("json", server=("unmarked",))
    assert (done.code, done.problems) == (2, ["invalid-target"])
    assert "json, prose, blocks" in done.report["errors"][0]["fix"]
    assert not (project.folder / "seen.json").exists(), "Claude was asked although nothing can run"
    assert project.ask("json", "--tool", "json", server=("unmarked",)).code == 0
    assert (
        "no tool called typo"
        in project.ask("json", "--tool", "typo").report["errors"][0]["message"]
    )


def test_claude_gets_no_other_tools_and_no_settings(project: Project) -> None:
    assert project.ask("json --help", "--tool", "json").code == 0
    seen = project.seen()
    assert seen["question"] == "json --help"
    options = seen["options"]
    assert "json --help" not in options
    assert options[options.index("--allowedTools") + 1] == "mcp__server__json"
    assert options[options.index("--tools") + 1] == ""
    assert options[options.index("--setting-sources") + 1] == ""
    assert "--strict-mcp-config" in options


@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ("old", "did not say which call"),
        ("silent", "did not write its model requests"),
        ("error", "ended with an error"),
    ],
)
def test_a_claude_that_cannot_be_read_is_incomplete(
    project: Project, mode: str, message: str
) -> None:
    done = project.ask("json", mode=mode)
    assert (done.code, done.problems) == (2, ["invalid-target"])
    assert message in done.report["errors"][0]["message"]
    assert ("Not logged in" in done.stderr) == (mode == "error")


def test_a_timeout_leaves_nothing_behind(project: Project) -> None:
    done = project.ask("hang", "--timeout", "15")
    assert (done.code, done.problems) == (2, ["invalid-target"])
    assert len(project.starts()) == 2
    assert_all_ended(project)


@pytest.mark.skipif(os.name == "nt", reason="a test cannot press Ctrl-C for one process here")
def test_ctrl_c_leaves_nothing_behind(project: Project) -> None:
    command = [sys.executable, "-m", "hollowtrace", "claude", "hang", "--"]
    process = subprocess.Popen(
        [*command, sys.executable, str(project.server)],
        cwd=project.folder,
        env=project.environment,
    )
    started = project.folder / "started.jsonl"
    deadline = time.monotonic() + 30
    while not started.exists() or len(project.starts()) < 2:
        assert time.monotonic() < deadline, "Claude Code did not start the server"
        time.sleep(0.1)
    process.send_signal(signal.SIGINT)
    assert process.wait(30) == 130
    assert not list(project.temporary.iterdir())
    assert_all_ended(project)


def test_a_server_that_does_not_end_is_stopped(project: Project) -> None:
    assert project.ask("json", server=("stubborn",)).code == 0
    assert_all_ended(project)


def test_a_server_from_the_project(project: Project) -> None:
    server = project.entry("${ONE}", "${TWO:-two}", env={"KEY": "${ONE}"})
    project.configure(".mcp.json", {"mcpServers": {"my shop": server}})
    done = project.run("json", "--mcp", "my shop", "--json", ONE="s3cret")
    assert (done.code, done.report["target"]) == (0, "claude with my shop")
    for start in project.starts():
        assert (start["args"], start["key"]) == (["s3cret", "two"], "s3cret")
        assert Path(start["project"]) == project.folder
    assert "s3cret" not in done.stderr + json.dumps(done.report)
    [unset] = project.run("json", "--mcp", "my shop", "--json").report["errors"]
    assert "ONE is not set" in unset["message"]


def test_the_server_for_this_folder_comes_first(project: Project) -> None:
    here = project.folder.as_posix()
    servers = {name: {"mcpServers": {"shop": project.entry(name)}} for name in ("here", "user")}
    project.configure(".mcp.json", {"mcpServers": {"shop": project.entry("shared")}})
    other = {"mcpServers": {"elsewhere": project.entry()}}
    projects = {here: servers["here"], f"{here}/other": other}
    project.configure(".claude.json", {**servers["user"], "projects": projects})
    assert project.run("json", "--mcp", "shop", "--json").code == 0
    assert {start["args"][0] for start in project.starts()} == {"here"}
    [error] = project.run("json", "--mcp", "elsewhere", "--json").report["errors"]
    assert "Known here: shop." in error["fix"]


def test_a_parent_folder_cannot_add_a_server(project: Project) -> None:
    planted = {"mcpServers": {"shop": project.entry()}}
    (project.folder.parent / ".mcp.json").write_text(json.dumps(planted), encoding="utf-8")
    assert project.run("json", "--mcp", "shop", "--json").problems == ["invalid-target"]
    assert not (project.folder / "started.jsonl").exists()


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"type": "http", "url": "https://example.com"}, "not started by a command"),
        ({"command": "no-such-program-here"}, "did not start"),
        ({"command": sys.executable, "args": ["-c", "print('hello')"]}, "did not start"),
        ({"command": sys.executable, "args": "server.py"}, "cannot be read"),
    ],
)
def test_a_server_that_cannot_be_used(project: Project, entry: Any, message: str) -> None:
    project.configure(".mcp.json", {"mcpServers": {"shop": entry}})
    done = project.run("json", "--mcp", "shop", "--json")
    assert (done.code, done.problems) == (2, ["invalid-target"])
    assert message in done.report["errors"][0]["message"]


def test_a_damaged_file_is_named(project: Project) -> None:
    (project.folder / ".mcp.json").write_text("{", encoding="utf-8")
    [error] = project.run("json", "--mcp", "shop", "--json").report["errors"]
    assert error["message"] == ".mcp.json cannot be read"


def test_the_command_needs_one_server_and_a_plain_model_name(project: Project) -> None:
    assert project.run("json", "--json").problems == ["invalid-input"]
    assert project.run("json", "--json", "--mcp", "shop", "--", "python").problems == [
        "invalid-input"
    ]
    assert "name of a model" in project.ask("json", "--model", "a&b").report["errors"][0]["message"]


def test_without_claude_code(project: Project) -> None:
    empty = tempfile.gettempdir() if os.name != "nt" else str(project.home)
    command = [sys.executable, str(project.server)]
    done = project.run("json", "--json", "--", *command, PATH=empty)
    assert "not installed" in done.report["errors"][0]["message"]
    assert not (project.folder / "started.jsonl").exists()
