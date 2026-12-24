"""Ask the real Claude Code a question and check what its model received.

hollowtrace contextloss check_claude.py:run

It needs Claude Code 2.1.274 or newer, signed in. A Claude subscription is enough.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import shop_server

from hollowtrace import ContextRecorder

QUESTION = (
    "How many EU orders are there, and how many of them are refunded? Answer in one sentence."
)
PREFIX = "mcp__shop__"  # Claude Code puts the name of the MCP server in front of its tools


def run(recorder: ContextRecorder) -> None:
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        print(ask_claude(folder))
        replay(recorder, folder)


def ask_claude(folder: Path) -> str:
    """Run Claude Code once. It leaves the raw results and every model request in the folder."""
    claude = shutil.which("claude")
    if claude is None:
        raise RuntimeError("Claude Code is not installed, or not on the PATH")
    server = {
        "command": sys.executable,
        "args": [str(Path(__file__).resolve())],  # runs serve_and_log() below
        "env": {"RAW_RESULTS": str(folder / "results.jsonl")},
    }
    config = folder / "mcp.json"
    config.write_text(json.dumps({"mcpServers": {"shop": server}}), encoding="utf-8")
    command = [claude, "-p", QUESTION, "--model", "haiku", "--no-session-persistence"]
    command += ["--mcp-config", str(config), "--strict-mcp-config"]
    command += ["--allowedTools", f"{PREFIX}list_orders"]
    command += [
        "--tools",
        "",
        "--setting-sources",
        "",
    ]  # none of its own tools, none of your settings
    save_requests = {
        "CLAUDE_CODE_ENABLE_TELEMETRY": "1",
        "OTEL_LOGS_EXPORTER": "none",  # nothing is sent anywhere, only the files are written
        "OTEL_LOG_RAW_API_BODIES": f"file:{folder / 'requests'}",
    }
    done = subprocess.run(
        command,
        cwd=folder,
        env=os.environ | save_requests,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        timeout=300,
        check=False,
    )
    if done.returncode != 0:
        raise RuntimeError(f"Claude Code exited with {done.returncode}")
    return done.stdout.strip()


def replay(recorder: ContextRecorder, folder: Path) -> None:
    """Give the recorder what happened, in order: each request, the reply, then the tools it ran."""
    results = read_lines(folder / "results.jsonl")
    for exchange in read_lines(folder / "requests" / "index.jsonl"):
        recorder.request(read_body(folder, exchange["request_file"]))
        reply = recorder.reply(read_body(folder, exchange["response_file"]))
        called = [b for b in reply["content"] if b.get("name", "").startswith(PREFIX)]
        for _ in called[: len(results)]:
            record_result(recorder, **results.pop(0))
    for result in results:  # should not happen. The check then says that a run has no call
        record_result(recorder, **result)


def record_result(recorder: ContextRecorder, tool: str, arguments: Any, result: Any) -> None:
    """The tool ran in another process, so wrap a function that returns what it returned."""
    recorder.tool(name=PREFIX + tool)(lambda **_: result)(**arguments)


def read_lines(file: Path) -> list[Any]:
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]


def read_body(folder: Path, name: str) -> Any:
    return json.loads((folder / "requests" / Path(name).name).read_text(encoding="utf-8"))


def serve_and_log() -> None:
    """The MCP server that Claude Code starts: the real one, plus a line for each raw result."""

    def log(tool: str, arguments: Any, result: Any) -> None:
        with Path(os.environ["RAW_RESULTS"]).open("a", encoding="utf-8") as file:
            line = {"tool": tool, "arguments": arguments, "result": result}
            file.write(json.dumps(line) + "\n")

    shop_server.serve(on_result=log)


if __name__ == "__main__":
    serve_and_log()
