"""Ask the real Codex or Antigravity a question and check what it received from your tool.

hollowtrace contextloss check_agents.py:codex
hollowtrace contextloss check_agents.py:antigravity

Each needs its command, codex or agy, signed in. A subscription is enough.

This compares the raw result with what the agent says it received, not with a model request. If a
row is missing there, the model cannot have it. If nothing is missing, the agent got everything,
but what its model then read is not checked.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import shop_server

from hollowtrace import ContextRecorder

QUESTION = (
    "How many EU orders are there, and how many of them are refunded? "
    "Use the list_orders tool of the shop server. Answer in one sentence."
)


def codex(recorder: ContextRecorder) -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as name:
        folder = Path(name)
        server = shop(folder)
        options = {
            "mcp_servers.shop.command": server["command"],
            "mcp_servers.shop.args": server["args"],
            "mcp_servers.shop.default_tools_approval_mode": "approve",
        }
        # A clean run: no saved session, none of your settings, and no writing to files.
        command = ["exec", "--json", "--ephemeral", "--ignore-user-config", "--ignore-rules"]
        command += ["--skip-git-repo-check", "--sandbox", "read-only"]
        for key, value in options.items():
            command += ["-c", f"{key}={json.dumps(value)}"]
        events = start(folder, "codex", *command, QUESTION)
        items = [e["item"] for e in events if e["type"] == "item.completed"]
        print(*(i["text"] for i in items if i["type"] == "agent_message"), sep="\n")
        calls = [i for i in items if i["type"] == "mcp_tool_call" and i["server"] == "shop"]
        received = [(c["tool"], c["arguments"], (c["result"] or {}).get("content")) for c in calls]
        compare(recorder, folder, received)


def antigravity(recorder: ContextRecorder) -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as name:
        folder = Path(name)
        config = folder / ".agents" / "mcp_config.json"
        config.parent.mkdir()
        config.write_text(json.dumps({"mcpServers": {"shop": shop(folder)}}), encoding="utf-8")
        allow = {"permissions": {"allow": ["mcp(shop/list_orders)"]}}  # for this run only
        command = ["--output-format", "stream-json", "--settings", json.dumps(allow)]
        events = start(folder, "agy", *command, "--print", QUESTION)
        print(*(e["result"]["response"].strip() for e in events if e["event"] == "result"))
        steps = [e["step_update"] for e in events if e["event"] == "step_update"]
        received = []
        for step in steps:
            if step.get("tool_name") == "call_mcp_tool" and step["state"] != "ACTIVE":
                call = step["tool_info"]["parameters"]
                if call["ServerName"] == "shop":
                    output = step["tool_info"].get("output")
                    received.append((call["ToolName"], call["Arguments"], output))
        compare(recorder, folder, received)


def shop(folder: Path) -> dict[str, Any]:
    """How the agent starts the MCP server. It runs serve_and_log() below."""
    script = str(Path(__file__).resolve())
    return {"command": sys.executable, "args": [script, str(folder / "results.jsonl")]}


def start(folder: Path, name: str, *options: str) -> list[Any]:
    """Run the agent once in the folder and return the events that it prints."""
    program = shutil.which(name)
    if program is None:
        raise RuntimeError(f"{name} is not installed, or not on the PATH")
    done = subprocess.run(
        [program, *options],
        cwd=folder,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        timeout=300,
        check=False,
    )
    if done.returncode != 0:
        raise RuntimeError(f"{name} exited with {done.returncode}")
    return [json.loads(line) for line in done.stdout.splitlines()]


def compare(recorder: ContextRecorder, folder: Path, received: list[tuple[str, Any, Any]]) -> None:
    """Record the raw results, then what the agent received, in the form of a model request."""
    log = folder / "results.jsonl"
    for line in log.read_text(encoding="utf-8").splitlines() if log.exists() else []:
        run = json.loads(line)
        recorder.tool(name=run["tool"])(lambda result=run["result"], **_: result)(
            **run["arguments"]
        )
    messages: list[dict[str, Any]] = []
    for number, (tool, arguments, content) in enumerate(received, 1):
        if not content:
            # A failed call, or a result so large that Antigravity saved it to a file.
            raise RuntimeError(f"The agent does not show what it received from {tool}")
        function = {"name": tool, "arguments": json.dumps(arguments)}
        call = {"id": f"call_{number}", "type": "function", "function": function}
        messages.append({"role": "assistant", "tool_calls": [call]})
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": content})
    recorder.request({"messages": messages})


def serve_and_log(file: Path) -> None:
    """The MCP server that the agent starts: the real one, plus a line for each raw result."""

    def log(tool: str, arguments: Any, result: Any) -> None:
        with file.open("a", encoding="utf-8") as lines:
            line = {"tool": tool, "arguments": arguments, "result": result}
            lines.write(json.dumps(line) + "\n")

    shop_server.serve(on_result=log)


if __name__ == "__main__":
    serve_and_log(Path(sys.argv[1]))
