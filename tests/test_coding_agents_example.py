"""The Codex and Antigravity example, with stand-ins that speak MCP and print the same events."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples" / "coding_agents"
AGENTS = {"codex": "codex", "antigravity": "agy"}  # the function and the command it starts

STAND_IN = """
import json, os, subprocess, sys
from pathlib import Path

codex, options = sys.argv[1] == "codex", sys.argv[2:]
if codex:
    pairs = (o.split("=", 1) for o in options if o.startswith("mcp_servers.shop."))
    server = {key.rpartition(".")[2]: json.loads(value) for key, value in pairs}
    assert server["default_tools_approval_mode"] == "approve"
else:
    config = json.loads(Path(".agents/mcp_config.json").read_text(encoding="utf-8"))
    server = config["mcpServers"]["shop"]
    settings = json.loads(options[options.index("--settings") + 1])
    assert settings == {"permissions": {"allow": ["mcp(shop/list_orders)"]}}

def message(number, method, **params):
    return json.dumps({"jsonrpc": "2.0", "id": number, "method": method, "params": params})

regions = () if os.environ.get("NO_CALL") else ("EU", "US")
lines = [message(0, "initialize", protocolVersion="2025-06-18")]
for number, region in enumerate(regions, 1):
    lines.append(message(number, "tools/call", name="list_orders", arguments={"region": region}))
done = subprocess.run(
    [server["command"], *server["args"]], text=True,
    input="\\n".join(lines) + "\\n", stdout=subprocess.PIPE, check=True,
)
answers = {a["id"]: a["result"] for a in map(json.loads, done.stdout.splitlines())}
large = os.environ.get("TOO_LARGE")

def show(event):
    print(json.dumps(event))

for number, region in enumerate(regions, 1):
    content, arguments = answers[number]["content"], {"region": region}
    if codex:
        item = {"type": "mcp_tool_call", "server": "shop", "tool": "list_orders"}
        item |= {"arguments": arguments, "result": None if large else {"content": content}}
        show({"type": "item.started", "item": item | {"result": None}})
        show({"type": "item.completed", "item": item})
    else:
        call = {"Arguments": arguments, "ServerName": "shop", "ToolName": "list_orders"}
        step = {"tool_name": "call_mcp_tool", "tool_info": {"parameters": call}}
        show({"event": "step_update", "step_update": step | {"state": "ACTIVE"}})
        output = {} if large else {"output": content[0]["text"]}
        step |= {"state": "DONE", "tool_info": {"parameters": call} | output}
        show({"event": "step_update", "step_update": step})
if codex:
    show({"type": "item.completed", "item": {"type": "agent_message", "text": "120 orders."}})
    show({"type": "turn.completed", "usage": {}})
else:
    show({"event": "result", "result": {"response": "120 orders.\\n"}})
"""


@pytest.fixture(params=AGENTS)
def agent(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture
def example(tmp_path: Path, agent: str, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A copy of the example, and a folder with the stand-in first on the PATH."""
    folder = tmp_path / "example"
    shutil.copytree(EXAMPLE, folder, ignore=shutil.ignore_patterns("__pycache__"))
    commands = tmp_path / "bin"
    commands.mkdir()
    script = commands / "stand_in.py"
    script.write_text(STAND_IN, encoding="utf-8")
    name = AGENTS[agent]
    if os.name == "nt":
        (commands / f"{name}.cmd").write_text(f'@"{sys.executable}" "{script}" {name} %*\n')
    else:
        command = commands / name
        command.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" {name} "$@"\n')
        command.chmod(0o755)
    monkeypatch.setenv("PATH", f"{commands}{os.pathsep}{os.environ['PATH']}")
    return folder


def check(folder: Path, agent: str, **environment: str) -> tuple[int, dict[str, object], str]:
    command = [sys.executable, "-m", "hollowtrace", "contextloss", f"check_agents.py:{agent}"]
    env = os.environ | {"PYTHONPATH": str(ROOT), **environment}
    done = subprocess.run(
        [*command, "--json"],
        cwd=folder,
        env=env,
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    return done.returncode, json.loads(done.stdout), done.stderr


def test_every_order_reaches_the_agent(example: Path, agent: str) -> None:
    exit_code, report, stderr = check(example, agent)
    assert (exit_code, report["status"], report["notes"]) == (0, "clean", [])
    assert "120 orders." in stderr


def test_a_row_limit_is_found(example: Path, agent: str) -> None:
    server = example / "shop_server.py"
    original = server.read_text(encoding="utf-8")
    assert original.count("json.dumps(orders)") == 1
    server.write_text(original.replace("json.dumps(orders)", "json.dumps(orders[:20])"))
    exit_code, report, _ = check(example, agent)
    assert (exit_code, report["errors"]) == (1, [])
    assert [(f["code"], f["count"]) for f in report["findings"]] == [("missing-record", 40)] * 2


@pytest.mark.parametrize("problem", ["TOO_LARGE", "NO_CALL"])
def test_nothing_to_compare_is_not_clean(example: Path, agent: str, problem: str) -> None:
    exit_code, report, _ = check(example, agent, **{problem: "1"})
    assert (exit_code, report["status"], report["findings"]) == (2, "incomplete", [])


def test_without_the_agent_the_run_is_incomplete(example: Path, agent: str, tmp_path: Path) -> None:
    exit_code, report, _ = check(example, agent, PATH=str(tmp_path))
    assert (exit_code, report["status"]) == (2, "incomplete")


def test_both_agent_examples_have_the_same_server() -> None:
    copies = [ROOT / "examples" / name / "shop_server.py" for name in ("claude_code", EXAMPLE.name)]
    assert copies[0].read_bytes() == copies[1].read_bytes()
