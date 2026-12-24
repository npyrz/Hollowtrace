"""Antigravity runs this around every tool call and before every model call.

It denies every tool but the ones that were allowed, and writes down what each tool gave back. The
run before a model call only notes which conversation this is.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def allows(call: dict[str, Any], server: str, tools: list[str]) -> bool:
    given = call.get("args") or {}
    if call["name"] == "call_mcp_tool":
        return given.get("ServerName") == server and given.get("ToolName") in tools
    if call["name"] == "read_file":
        # Antigravity keeps the description of each tool in a file that the model reads first.
        place = str(given.get("Path", "")).replace("\\", "/")
        return any(place.endswith(f"/mcp/{server}/{tool}.json") for tool in tools)
    return False


def main() -> None:
    settings = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    event = json.loads(sys.stdin.buffer.read())
    entry = {"conversation": event["conversationId"]}
    decision: dict[str, Any] = {}
    if call := event.get("toolCall"):
        given = call.get("args") or {}
        entry |= {"step": event["stepIdx"]}
        entry |= {"server": given.get("ServerName"), "tool": given.get("ToolName")}
    if event["hookEventName"] == "PreToolUse":
        entry["allowed"] = allows(call, settings["server"], settings["tools"])
        decision = {"decision": "allow" if entry["allowed"] else "deny"}
        if not entry["allowed"]:
            decision["reason"] = "Hollowtrace allows only the tools that were named"
    elif event["hookEventName"] == "PostToolUse":
        entry |= {"result": event.get("result"), "error": event.get("error")}
    with Path(settings["log"]).open("a", encoding="utf-8") as log:
        log.write(json.dumps(entry) + "\n")
    print(json.dumps(decision))


if __name__ == "__main__":
    main()
