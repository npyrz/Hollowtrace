"""A folder with an MCP server, and a PATH where a script stands in for a coding agent."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, NamedTuple

ROOT = Path(__file__).resolve().parent.parent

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
    """``command`` is the one of Hollowtrace, and ``program`` is what it runs."""

    def __init__(self, folder: Path, command: str, program: str, stand_in: str) -> None:
        self.command = command
        self.folder = folder / "project"
        self.temporary = folder / "temporary"
        self.home = folder / "home"
        programs = folder / "bin"
        for new in (self.folder, self.temporary, self.home, programs):
            new.mkdir()
        self.server = self.folder / "server.py"
        self.server.write_text(SERVER, encoding="utf-8")
        script = programs / "stand_in.py"
        script.write_text(stand_in, encoding="utf-8")
        if os.name == "nt":
            (programs / f"{program}.cmd").write_text(f'@"{sys.executable}" "{script}" %*\n')
        else:
            executable = programs / program
            executable.write_text(f'#!/bin/sh\n"{sys.executable}" "{script}" "$@"\n')
            executable.chmod(0o755)
        self.environment = os.environ | {
            "PATH": f"{programs}{os.pathsep}{os.environ['PATH']}",
            "PYTHONPATH": str(ROOT),
            "CLAUDE_CONFIG_DIR": str(self.home),
            "CODEX_HOME": str(self.home),
            "XDG_CONFIG_HOME": str(self.home),
            "HOME": str(self.home),
            "USERPROFILE": str(self.home),
            "STAND_IN_FOLDER": str(self.folder),
            **dict.fromkeys(("TMPDIR", "TEMP", "TMP"), str(self.temporary)),
        }

    def run(self, *arguments: str, **environment: str) -> Done:
        done = subprocess.run(
            [sys.executable, "-m", "hollowtrace", self.command, *arguments],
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
        return self.run(tools, "--json", *options, "--", *command, MODE=mode)

    def configure(self, file: str, settings: Any) -> None:
        place = (self.home if file in (".claude.json", "config.toml") else self.folder) / file
        place.parent.mkdir(parents=True, exist_ok=True)
        place.write_text(json.dumps(settings), encoding="utf-8")

    def entry(self, *arguments: str, **more: Any) -> dict[str, Any]:
        return {"command": sys.executable, "args": [str(self.server), *arguments], **more}

    def starts(self) -> list[dict[str, Any]]:
        lines = (self.folder / "started.jsonl").read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines]

    def seen(self) -> dict[str, Any]:
        found: dict[str, Any] = json.loads((self.folder / "seen.json").read_text())
        return found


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
