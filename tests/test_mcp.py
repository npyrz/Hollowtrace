"""Exercise discovery over real pipes, including the list of messages the server receives."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from hollowtrace.cli import main

SERVER = """
import json, sys, time
from pathlib import Path

print("private diagnostic", file=sys.stderr)
mode = sys.argv[1]
tool = {"name": "search", "inputSchema": {"type": "object"}, "description": "private description",
        "annotations": {"readOnlyHint": True}}
for line in sys.stdin:
    request = json.loads(line)
    method = request["method"]
    with Path("requests").open("a") as log:
        print(method, file=log)
    if method == "notifications/initialized":
        continue
    if mode == "silent":
        time.sleep(30)
    if method == "initialize":
        result = {"capabilities": {} if mode == "unsupported" else {"tools": {}},
                  "protocolVersion": request["params"]["protocolVersion"],
                  "serverInfo": {"name": "test", "version": "1"}}
    elif method == "tools/list":
        if mode == "empty":
            result = {"tools": []}
        elif mode == "broken":
            result = {"tools": "private data"}
        elif mode == "invalid":
            result = {"tools": [tool, tool, {"name": "", "inputSchema": {"type": "array"}},
                      {"name": "update", "outputSchema": {"type": "object", "required": [3]}}]}
        elif mode == "loop" or request["params"] == {}:
            result = {"tools": [tool], "nextCursor": "private cursor"}
        else:
            assert request["params"] == {"cursor": "private cursor"}
            result = {"tools": [dict(tool, name="delete", annotations={})]}
    else:
        raise AssertionError(method)
    print(json.dumps({"jsonrpc": "2.0", "method": "notifications/message"}))
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
"""


@pytest.fixture
def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    monkeypatch.chdir(tmp_path)
    Path("server.py").write_text(SERVER, encoding="utf-8")
    return ["--", sys.executable, "server.py"]


def test_pages_and_no_calls(server: list[str], capfd: pytest.CaptureFixture[str]) -> None:
    args = ["mcp", "--json", "--require-tool", "delete", "--require-tool", "search"]
    assert main([*args, *server, "--json", "private argument"]) == 0
    out, err = capfd.readouterr()
    assert "private" not in out + err
    report = json.loads(out)
    assert report["check"] == "mcp"
    assert report["details"]["tools"] == ["delete", "search"]
    assert Path("requests").read_text().splitlines() == [
        "initialize",
        "notifications/initialized",
        "tools/list",
        "tools/list",
    ]


def test_findings(server: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["mcp", "--json", "--require-tool", "refund", *server, "invalid"]) == 1
    findings = json.loads(capsys.readouterr().out)["findings"]
    assert [item["code"] for item in findings] == [
        "duplicate-tool",
        "empty-tool-name",
        "invalid-tool-schema",
        "invalid-tool-schema",
        "invalid-tool-schema",
        "missing-tool",
    ]
    assert findings[-1]["where"]["tool"] == "refund"


def test_terminal(server: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["mcp", "--require-tool", "refund", *server, "ok"]) == 1
    out = capsys.readouterr().out
    assert "missing-tool" in out
    assert "refund" in out
    assert "delete, search" in out


@pytest.mark.parametrize("mode", ["silent", "loop", "broken", "empty", "unsupported"])
def test_incomplete(server: list[str], mode: str, capfd: pytest.CaptureFixture[str]) -> None:
    assert main(["mcp", "--json", "--timeout", "1", *server, mode]) == 2
    out, err = capfd.readouterr()
    assert "private" not in out + err
    assert json.loads(out)["status"] == "incomplete"


@pytest.mark.parametrize(
    "args", [[], ["--timeout", "0", "--", "ignored"], ["--", "absent-server-4321"]]
)
def test_bad_command(args: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["mcp", "--json", *args]) == 2
    assert json.loads(capsys.readouterr().out)["errors"]
