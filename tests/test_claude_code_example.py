"""The Claude Code example, with a stand-in that speaks the same MCP and writes the same files."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples" / "claude_code"
RECORDED = EXAMPLE / "recorded.jsonl"

STAND_IN = """
import json, os, subprocess, sys
from pathlib import Path

options = sys.argv[1:]
config = json.loads(Path(options[options.index("--mcp-config") + 1]).read_text(encoding="utf-8"))
server = config["mcpServers"]["shop"]
folder = Path(os.environ["OTEL_LOG_RAW_API_BODIES"].removeprefix("file:"))
folder.mkdir()

def message(number, method, **params):
    return json.dumps({"jsonrpc": "2.0", "id": number, "method": method, "params": params})

TOOL, regions = "mcp__shop__list_orders", ("EU", "US")
lines = [message(0, "initialize", protocolVersion="2025-06-18"), message(1, "tools/list")]
lines.insert(1, json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}))
for number, region in enumerate(regions, 2):
    lines.append(message(number, "tools/call", name="list_orders", arguments={"region": region}))
done = subprocess.run(
    [server["command"], *server["args"]], env=os.environ | server["env"], text=True,
    input="\\n".join(lines) + "\\n", stdout=subprocess.PIPE, check=True,
)
answers = {a["id"]: a["result"] for a in map(json.loads, done.stdout.splitlines())}
assert [tool["name"] for tool in answers[1]["tools"]] == ["list_orders"]

calls = [
    {"type": "tool_use", "id": f"toolu_{r}", "name": TOOL, "input": {"region": r}}
    for r in regions
]
outputs = [
    {"type": "tool_result", "tool_use_id": f"toolu_{r}", "content": answers[n]["content"]}
    for n, r in enumerate(regions, 2)
]
question = [{"role": "user", "content": options[options.index("-p") + 1]}]
exchanges = [
    ({"thread": {"type": "create"}, "messages": question}, calls),
    ({"previous_message_id": "msg_0", "messages": [{"role": "user", "content": outputs}]}, []),
]
with (folder / "index.jsonl").open("w") as index:
    for n, (request, content) in enumerate(exchanges):
        files = {"request_file": f"{n}.request.json", "response_file": f"{n}.response.json"}
        (folder / files["request_file"]).write_text(json.dumps(request))
        reply = {"role": "assistant", "content": [*content, {"type": "text", "text": "Done."}]}
        (folder / files["response_file"]).write_text(json.dumps(reply))
        index.write(json.dumps(files) + "\\n")
print("120 orders.")
"""


def check(folder: Path, target: str, **environment: str) -> tuple[int, dict[str, object], str]:
    command = [sys.executable, "-m", "hollowtrace", "contextloss", target, "--json"]
    env = os.environ | {"PYTHONPATH": str(ROOT), **environment}
    done = subprocess.run(
        command, cwd=folder, env=env, capture_output=True, encoding="utf-8", check=False
    )
    return done.returncode, json.loads(done.stdout), done.stderr


@pytest.fixture
def example(tmp_path: Path) -> Path:
    folder = tmp_path / "example"
    shutil.copytree(EXAMPLE, folder, ignore=shutil.ignore_patterns("__pycache__"))
    return folder


@pytest.fixture
def path_with_claude(tmp_path: Path) -> str:
    """A folder with a command named claude, first on the PATH."""
    folder = tmp_path / "bin"
    folder.mkdir()
    script = folder / "stand_in.py"
    script.write_text(STAND_IN, encoding="utf-8")
    if os.name == "nt":
        (folder / "claude.cmd").write_text(f'@"{sys.executable}" "{script}" %*\n')
    else:
        command = folder / "claude"
        command.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
        command.chmod(0o755)
    return f"{folder}{os.pathsep}{os.environ['PATH']}"


def test_every_order_reaches_claude(example: Path, path_with_claude: str) -> None:
    exit_code, report, stderr = check(example, "check_claude.py:run", PATH=path_with_claude)
    assert (exit_code, report["status"], report["notes"]) == (0, "clean", [])
    assert "120 orders." in stderr


def test_a_row_limit_is_found(example: Path, path_with_claude: str) -> None:
    server = example / "shop_server.py"
    original = server.read_text(encoding="utf-8")
    assert original.count("json.dumps(orders)") == 1
    server.write_text(original.replace("json.dumps(orders)", "json.dumps(orders[:20])"))
    exit_code, report, _ = check(example, "check_claude.py:run", PATH=path_with_claude)
    assert (exit_code, report["errors"]) == (1, [])
    assert [(f["code"], f["count"]) for f in report["findings"]] == [("missing-record", 40)] * 2


def test_without_claude_code_the_run_is_incomplete(example: Path, tmp_path: Path) -> None:
    exit_code, report, _ = check(example, "check_claude.py:run", PATH=str(tmp_path))
    assert (exit_code, report["status"]) == (2, "incomplete")


def test_the_recording_holds_nothing_but_the_tool_call_and_the_answer() -> None:
    allowed = {"model", "thread", "previous_message_id", "messages"}
    for line in RECORDED.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event.get("event") != "request":
            continue
        assert set(event["value"]) <= allowed
        blocks = [block for m in event["value"]["messages"] for block in m["content"]]
        assert all(block["type"] == "tool_result" for block in blocks)
