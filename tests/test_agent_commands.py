"""``hollowtrace codex``, ``antigravity`` and ``opencode``, with a stand-in for each agent.

The proxy, the MCP server, the hook and the plugin are the real ones.
"""

from __future__ import annotations

import base64
import gzip
import json
import shutil
import subprocess
import sys
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest

from hollowtrace.agents import AGENTS, antigravity_hook, codex, opencode
from hollowtrace.agents.common import Call, pair
from hollowtrace.agents.servers import SetupError
from tests.stand_ins import Project, assert_all_ended

# The question is a list of tools to call. MODE says what goes wrong.
START = """
import json, os, subprocess, sys
from pathlib import Path

MODE = os.environ.get("MODE", "").split()
SEEN = Path(os.environ["STAND_IN_FOLDER"])
options = sys.argv[1:]
value = lambda name: options[options.index(name) + 1]

class Server:
    def __init__(self, command):
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.ask(0, "initialize", protocolVersion="2025-11-25", capabilities={})

    def ask(self, number, method, **params):
        message = {"jsonrpc": "2.0", "id": number, "method": method, "params": params}
        self.process.stdin.write(json.dumps(message).encode() + b"\\n")
        self.process.stdin.flush()
        while (answer := json.loads(self.process.stdout.readline())).get("id") != number:
            pass
        return answer.get("result") or {"content": [], "isError": True}

    def end(self):
        self.process.stdin.close()
        self.process.wait(20)

def text_of(result):
    return "\\n".join(block.get("text", "an image") for block in result["content"])

def cut(text):
    return text[: len(text) // 3], text[-len(text) // 3 :]
"""

CODEX = (
    START
    + """
import tomllib

if options[:2] == ["features", "list"]:
    print("apps  stable  true\\nshell_tool  stable  true")
    sys.exit()
if options[0] == "debug":
    folder = Path(options[-1])
    Path(value("-o")).write_text((folder / "state.json").read_text())
    sys.exit()
question = sys.stdin.read()
settings = tomllib.loads("\\n".join(b for a, b in zip(options, options[1:]) if a == "-c"))
seen = {"options": options, "question": question, "settings": settings, "cwd": os.getcwd()}
(SEEN / "seen.json").write_text(json.dumps(seen))
if "error" in MODE:
    print(json.dumps({"type": "error", "message": "Not logged in"}))
    sys.exit(1)
[(name, entry)] = settings["mcp_servers"].items()
server = Server([entry["command"], *entry["args"]])
items, tool_calls, cells, order = {}, {}, {}, []

def printed(*texts):
    order.append(f"item:{len(order)}")
    parts = [{"type": "text", "text": text} for text in ("Script completed\\nOutput:\\n", *texts)]
    items[order[-1]] = {
        "kind": "custom_tool_call_output", "accepted_seq": len(order), "body": {"parts": parts},
        "call_id": f"call-{len(order)}",
    }
    source = "text(1)"
    if "limit" in MODE:
        limit = 10 if "asked" in MODE else 100000
        source = f'// @exec: {{"max_output_tokens": {limit}}}\\n{source}'
    items[f"script:{len(order)}"] = {
        "kind": "custom_tool_call", "accepted_seq": len(order) - 0.5,
        "call_id": f"call-{len(order)}", "body": {"parts": [{"type": "code", "source": source}]},
    }
    return order[-1]

for n, tool in enumerate(question.split()):
    call_id = f"exec-{n}"
    result = server.ask(
        n + 1, "tools/call", name=tool, arguments={"n": n}, _meta={"callId": call_id}
    )
    shown = {"content": result["content"], "structured_content": result.get("structuredContent")}
    if "lossy" in MODE:
        shown = {"content": [{"type": "text", "text": "[]"}], "structured_content": None}
    text = json.dumps(result, separators=(",", ":"))
    if "plain" in MODE:
        text = text_of(result)
    head, tail = cut(text)
    mark = "Warning: truncated output (original token count: 99999)\\nTotal output lines: 1\\n\\n"
    if "quiet" in MODE:
        mark = ""
    if "cut" in MODE:
        text = f"{mark}{head}\\u202699 tokens truncated\\u2026{tail}"
    if "cut-own" in MODE:
        text = f"{mark}open open open\\u202699 tokens truncated\\u2026open"
    if "omitted" in MODE:
        text = "[omitted 2 text items ...]"
    if "count" in MODE:
        text = "3"
    outputs = [] if "later" in MODE else [printed(text)]
    if "later" in MODE:
        outputs = [printed("stored")]
        printed(text)
    if "unread" not in MODE:
        item = {"id": f"item_{n}", "type": "mcp_tool_call", "server": name, "tool": tool}
        item |= {"arguments": {"n": n}, "result": shown}
        print(json.dumps({"type": "item.completed", "item": item}))
    cells[f"cell-{n}"] = {"output_item_ids": outputs}
    tool_calls[call_id] = {
        "requester": {"type": "code_cell", "code_cell_id": f"cell-{n}"},
        "model_visible_output_item_ids": [],
    }
    if "direct" in MODE:
        tool_calls[call_id]["requester"] = {"type": "model"}
        tool_calls[call_id]["model_visible_output_item_ids"] = outputs
        items[outputs[0]]["body"]["parts"] = [{"type": "text", "text": text_of(result)}]
server.end()
if "silent" not in MODE:
    folder = Path(os.environ["CODEX_ROLLOUT_TRACE_ROOT"]) / "trace-1"
    folder.mkdir(parents=True)
    state = {
        "recording_status": "partial" if "partial" in MODE else "complete",
        "tool_calls": tool_calls, "code_cells": cells,
        # Names in the real file are not in order either.
        "conversation_items": dict(sorted(items.items(), reverse=True)),
        "inference_calls": {"a": {"request_item_ids": []}, "b": {"request_item_ids": order}},
    }
    (folder / "state.json").write_text(json.dumps(state))
print(json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "3."}}))
"""
)

ANTIGRAVITY = (
    START
    + """
if options[:2] == ["conversations", "clean"]:
    (SEEN / "deleted.json").write_text(json.dumps(options))
    sys.exit()
line = json.loads(sys.stdin.readline())
settings = json.loads(Path(value("--settings")).read_text())
seen = {"options": options, "message": line, "settings": settings, "cwd": os.getcwd()}
(SEEN / "seen.json").write_text(json.dumps(seen))
conversation = "01234567-89ab-cdef-0123-456789abcdef"
kept = Path.home() / ".gemini" / "antigravity-cli" / "brain" / conversation
kept.mkdir(parents=True)

def end(status, **more):
    print(json.dumps({"event": "result", "result": {"status": status, **more}}))

[hooks] = json.loads(Path(".agents/hooks.json").read_text()).values()

def hook(event, **more):
    for entry in hooks[event]:
        for handler in entry.get("hooks", [entry]):
            if "no-hook" in MODE:
                continue
            given = {"hookEventName": event, "conversationId": conversation, **more}
            done = subprocess.run(
                handler["command"], shell=True, input=json.dumps(given), capture_output=True,
                encoding="utf-8", check=True,
            )
            return json.loads(done.stdout)
    return {}

hook("PreInvocation")
if "error" in MODE:
    end("ERROR", error="Not logged in")
    sys.exit(1)
[(name, entry)] = json.loads(Path(".agents/mcp_config.json").read_text())["mcpServers"].items()
server = Server([entry["command"], *entry["args"]])
decisions = []
for n, tool in enumerate(line["message"]["content"].split(), start=4):
    call = {"name": "call_mcp_tool", "args": {"ServerName": name, "ToolName": tool}}
    if tool == "shell":
        call = {"name": "run_command", "args": {"CommandLine": "echo hi"}}
    decision = hook("PreToolUse", toolCall=call, stepIdx=n)
    decisions.append(decision)
    if tool == "shell" or decision.get("decision") == "deny" and "ignore-hook" not in MODE:
        continue
    token = "other" if "no-step" in MODE else f"token:{n}"
    result = server.ask(
        n, "tools/call", name=tool, arguments={}, _meta={"progressToken": token}
    )
    text = text_of(result)
    if "file" in MODE:
        text = "The output was large and was saved to: file:///output.txt"
    error = "it took too long" if "late" in MODE else ""
    hook("PostToolUse", toolCall=call, stepIdx=n, result=text, error=error)
server.end()
(SEEN / "decisions.json").write_text(json.dumps(decisions))
end("SUCCESS", response="There are 3.")
"""
)

OPENCODE = (
    START
    + """
import base64, re

if options[:2] == ["session", "delete"]:
    (SEEN / "deleted.json").write_text(json.dumps(options))
    sys.exit()
question = sys.stdin.read()
settings = json.loads(Path("opencode.json").read_text())
seen = {"options": options, "question": question, "settings": settings, "cwd": os.getcwd()}
(SEEN / "seen.json").write_text(json.dumps(seen))
# The plugin itself is tested below. Here only the place of its log matters.
plugin = Path(".opencode/plugins/hollowtrace.js").read_text()
log = Path(json.loads(re.search(r'appendFileSync\\(("[^"]+")', plugin)[1]))

def note(**entry):
    if "silent" not in MODE:
        with log.open("a") as file:
            file.write(json.dumps(entry) + "\\n")

def request(messages):
    body = json.dumps({"messages": messages}).encode()
    note(session="ses_1", request=base64.b64encode(body).decode(), encoding=None)

messages = [{"role": "user", "content": question}]
request(messages)
if "error" in MODE:
    kind = "provider.free-limit" if "free" in MODE else "provider.unknown"
    error = {"type": kind, "message": "Free usage limit reached"}
    print(json.dumps({"type": "error", "error": error}))
    sys.exit(1)
[(name, entry)] = settings["mcp"]["servers"].items()
server = Server(entry["command"])
for n, tool in enumerate(question.split()):
    given = {} if "same" in MODE else {"n": n}
    result = server.ask(n + 1, "tools/call", name=tool, arguments=given)
    if "forgot" not in MODE:
        note(call=f"call_{n}", tool=f"{name}_{tool}", input=given, failed="late" in MODE)
    text = text_of(result)
    if "cut" in MODE:
        text = "\\n\\n[part of line 1 of 1 cut (78 KB)]\\n\\n".join(cut(text))
    function = {"name": f"{name}_{tool}", "arguments": json.dumps(given)}
    call = {"id": f"call_{n}", "type": "function", "function": function}
    messages.append({"role": "assistant", "content": None, "tool_calls": [call]})
    messages.append({"role": "tool", "tool_call_id": f"call_{n}", "content": text})
    request(messages)
server.end()
print("not JSON")
print(json.dumps({"type": "text", "part": {"text": "There are 3."}}))
"""
)

STAND_INS = {
    "codex": ("codex", CODEX),
    "antigravity": ("agy", ANTIGRAVITY),
    "opencode": ("opencode", OPENCODE),
}
SHAPES = "json prose blocks both"
every_agent = pytest.mark.parametrize("project", STAND_INS, indirect=True)


def only(name: str) -> Any:
    return pytest.mark.parametrize("project", [name], indirect=True)


@pytest.fixture
def project(request: pytest.FixtureRequest, tmp_path: Path) -> Project:
    return Project(tmp_path, request.param, *STAND_INS[request.param])


def notes(report: dict[str, Any]) -> set[str]:
    return {note["code"] for note in report["notes"]}


@every_agent
def test_every_shape_of_an_intact_result_is_clean(project: Project) -> None:
    done = project.ask(SHAPES)
    assert (done.code, done.report["status"]) == (0, "clean"), done.report
    assert done.report["details"]["comparisons"] >= 4
    assert done.report["target"] == f"{project.command} with an MCP server"
    assert "The model answered: " in done.stderr
    assert "script-chose" not in notes(done.report)
    assert_all_ended(project)


@every_agent
def test_nothing_is_written_into_the_project(project: Project) -> None:
    before = {path.name for path in project.folder.iterdir()}
    assert project.ask("json").code == 0
    stand_in = {"seen.json", "decisions.json", "deleted.json", "started.jsonl"}
    assert {path.name for path in project.folder.iterdir()} - stand_in == before
    assert Path(project.seen()["cwd"]) != project.folder
    # The server still runs where the user is.
    assert {Path(start["project"]) for start in project.starts()} == {project.folder}


@pytest.mark.parametrize(
    ("project", "mode", "code"),
    [
        ("codex", "cut", "broken-json"),
        ("codex", "cut later", "broken-json"),
        ("codex", "cut quiet", "broken-json"),
        ("codex", "cut quiet limit", "broken-json"),
        ("codex", "count lossy", "missing-record"),
        ("antigravity", "file", "replaced-by-text"),
        ("opencode", "cut", "broken-json"),
    ],
    indirect=["project"],
)
def test_a_loss_is_reported_with_advice_for_the_agent(
    project: Project, mode: str, code: str
) -> None:
    done = project.ask("json", mode=mode)
    findings = {finding["code"]: finding["fix"] for finding in done.report["findings"]}
    assert (done.code, code in findings) == (1, True), done.report
    if code != "missing-record":
        assert "Return fewer rows" in findings[code]


@pytest.mark.parametrize("mode", ["cut", "cut plain"])
@pytest.mark.parametrize("project", ["codex", "opencode"], indirect=True)
def test_a_cut_in_the_middle_is_one_finding(project: Project, mode: str) -> None:
    """The end arrived as well, so a number of missing records would be wrong."""
    done = project.ask(SHAPES, mode=mode)
    found = [(item["where"]["tool"], item["code"]) for item in done.report["findings"]]
    assert done.code == 1
    assert [tool for tool, _ in found] == SHAPES.split()
    assert {code for _, code in found} <= {"broken-json", "cut-off-text", "changed-value"}, found
    assert all("Return fewer rows" in item["fix"] for item in done.report["findings"])


@only("codex")
@pytest.mark.parametrize("mode", ["count", "later count", "cut limit asked"])
def test_what_the_script_of_the_model_leaves_out_is_no_loss(project: Project, mode: str) -> None:
    done = project.ask("json", mode=mode)
    assert (done.code, notes(done.report)) == (0, {"script-chose"})


@only("codex")
@pytest.mark.parametrize("mode", ["later", "direct"])
def test_other_ways_to_read_the_whole_result(project: Project, mode: str) -> None:
    done = project.ask("json both", mode=mode)
    assert (done.code, notes(done.report)) == (0, set())


@pytest.mark.parametrize(
    ("project", "mode", "problem"),
    [
        ("codex", "cut-own", "capture-unavailable"),
        ("codex", "cut-own quiet", "capture-unavailable"),
        ("codex", "omitted", "capture-unavailable"),
        ("codex", "count unread", "capture-unavailable"),
        ("codex", "silent", "invalid-target"),
        ("codex", "partial", "invalid-target"),
        ("antigravity", "no-hook", "capture-unavailable"),
        ("antigravity", "no-step", "capture-unavailable"),
        ("antigravity", "late", "capture-unavailable"),
        ("opencode", "silent", "invalid-target"),
        ("opencode", "forgot", "capture-unavailable"),
        ("opencode", "late", "capture-unavailable"),
    ],
    indirect=["project"],
)
def test_what_cannot_be_seen_is_incomplete(project: Project, mode: str, problem: str) -> None:
    done = project.ask("json", mode=mode)
    assert (done.code, problem in done.problems) == (2, True), done.report
    assert not done.report["findings"]


@every_agent
def test_an_image_is_incomplete_and_a_tool_error_is_not_a_loss(project: Project) -> None:
    assert project.ask("json image").problems == ["capture-unavailable"]
    done = project.ask("json failing")
    assert (done.code, sorted(done.statuses)) == (0, ["failed", "intact"])
    assert project.ask("failing").problems == ["nothing-compared"]


@every_agent
def test_an_agent_that_fails_is_incomplete(project: Project) -> None:
    done = project.ask("json", mode="error")
    assert (done.code, done.problems) == (2, ["invalid-target"])
    assert "ended with an error" in done.report["errors"][0]["message"]
    assert "Not logged in" in done.stderr or "Free usage limit reached" in done.stderr
    assert "Not logged in" not in json.dumps(done.report)


@only("opencode")
def test_a_refused_free_model_has_its_own_advice(project: Project) -> None:
    """Its own message only says that a limit is reached, which waiting would not solve."""
    done = project.ask("json", mode="error free")
    [error] = done.report["errors"]
    assert (done.code, "free models" in error["message"]) == (2, True)
    assert "--model" in error["fix"]


@every_agent
def test_a_timeout_leaves_nothing_behind(project: Project) -> None:
    done = project.ask("hang", "--timeout", "5")
    assert (done.code, done.problems) == (2, ["invalid-target"])
    assert "did not finish" in done.report["errors"][0]["message"]
    assert_all_ended(project)


@pytest.mark.parametrize(
    ("project", "used"),
    [("codex", None), ("antigravity", "the text"), ("opencode", "the text")],
    indirect=["project"],
)
def test_two_versions_of_a_result(project: Project, used: str | None) -> None:
    done = project.ask("short")
    assert done.code == 0
    said = f"gives the model only {used}"
    assert (said in done.stderr) == (used is not None)


@every_agent
def test_only_the_named_tool_reaches_the_server(project: Project) -> None:
    """The stand-ins ask for every tool. The proxy stops what the agent does not."""
    done = project.ask("json prose", "--tool", "json", mode="ignore-hook")
    assert done.report["details"]["comparisons"] >= 1
    assert "prose" not in {call["tool"] for call in done.report["details"]["calls"]}


@only("antigravity")
def test_antigravity_may_do_nothing_else(project: Project) -> None:
    done = project.ask("json shell prose", "--tool", "json")
    assert done.code == 0
    assert "The model also wanted to use prose. Allow it with --tool prose" in done.stderr
    decisions = json.loads((project.folder / "decisions.json").read_text())
    assert [decision["decision"] for decision in decisions] == ["allow", "deny", "deny"]
    rules = project.seen()["settings"]["permissions"]
    assert rules["allow"] == ["mcp(server/json)"]
    assert {"command(*)", "write_file(*)", "read_url(*)"} <= {*rules["deny"]}


def test_antigravity_may_read_only_the_description_of_a_tool() -> None:
    def allows(name: str, **given: str) -> bool:
        return antigravity_hook.allows({"name": name, "args": given}, "shop", ["orders"])

    assert allows("read_file", Path=r"C:\Users\me\.gemini\antigravity-cli\mcp\shop\orders.json")
    assert not allows("read_file", Path="/home/me/.gemini/antigravity-cli/mcp/shop/other.json")
    assert not allows("read_file", Path="/home/me/.ssh/id_rsa")
    assert not allows("call_mcp_tool", ServerName="other", ToolName="orders")
    assert not allows("write_file", Path="/x/mcp/shop/orders.json")


@pytest.mark.parametrize("mode", ["", "error"])
@pytest.mark.parametrize("project", ["antigravity", "opencode"], indirect=True)
def test_the_saved_conversation_is_deleted(project: Project, mode: str) -> None:
    project.ask("json", mode=mode)
    options = json.loads((project.folder / "deleted.json").read_text())
    if project.command == "opencode":
        assert options == ["session", "delete", "ses_1", "--standalone"]
    else:
        conversation = "01234567-89ab-cdef-0123-456789abcdef"
        assert options == ["conversations", "clean", "--yes", conversation]
        assert not (project.home / ".gemini/antigravity-cli/brain" / conversation).exists()


@every_agent
def test_the_question_is_not_an_option(project: Project) -> None:
    assert project.ask("json --yolo", "--tool", "json", "--model", "some/model").code in (0, 2)
    options = project.seen()["options"]
    assert not any("--yolo" in option for option in options)
    assert options[options.index("--model") + 1] == "some/model"
    assert "name of a model" in project.ask("json", "--model", "a&b").report["errors"][0]["message"]


@only("codex")
def test_codex_gets_nothing_else(project: Project) -> None:
    assert project.ask("json", "--tool", "json").code == 0
    seen = project.seen()
    options, settings = seen["options"], seen["settings"]
    assert {"--ephemeral", "--ignore-user-config", "--ignore-rules"} <= {*options}
    assert options[options.index("--sandbox") + 1] == "read-only"
    off = [b for a, b in pairwise(options) if a == "--disable"]
    assert off == ["apps", "shell_tool"], "only flags that this version knows"
    assert (settings["web_search"], settings["approval_policy"]) == ("disabled", "never")
    assert settings["mcp_servers"]["server"]["enabled_tools"] == ["json"]


@only("opencode")
def test_opencode_gets_nothing_else(project: Project) -> None:
    assert project.ask("json", "--tool", "json").code == 0
    seen = project.seen()
    assert "--auto" not in seen["options"]
    rules = seen["settings"]["agents"]["hollowtrace"]["permissions"]
    assert [(rule["action"], rule["effect"]) for rule in rules] == [
        ("*", "deny"),
        ("server_json", "allow"),
    ]


ENTRIES = {
    "codex": (
        ".codex/config.toml",
        "[mcp_servers.shop]\ncommand = {command}\nargs = {args}\nenv = {{ KEY = 's3cret' }}\n",
    ),
    "antigravity": (
        ".agents/mcp_config.json",
        '{{"mcpServers": {{"shop": {{"command": {command}, "args": {args},'
        ' "env": {{"KEY": "s3cret"}}}}}}}}',
    ),
    "opencode": (
        "opencode.jsonc",
        '{{\n  // my "shop"\n  "$schema": "https://opencode.ai/config.json",\n  "mcp": {{"servers":'
        ' {{"shop": {{"type": "local", "command": {both}, /* a, */\n'
        '  "environment": {{"KEY": "{{env:SECRET}}",}}, }}}}}},\n}}',
    ),
}


@every_agent
def test_a_server_from_the_settings_of_the_agent(project: Project) -> None:
    file, form = ENTRIES[project.command]
    args = [str(project.server), "one"]
    text = form.format(
        command=json.dumps(sys.executable),
        args=json.dumps(args),
        both=json.dumps([sys.executable, *args]),
    )
    place = project.folder / file
    place.parent.mkdir(exist_ok=True)
    place.write_text(text, encoding="utf-8")
    done = project.run("json", "--mcp", "shop", "--json", SECRET="s3cret")
    assert (done.code, done.report["target"]) == (0, f"{project.command} with shop"), done.report
    assert {(start["args"][0], start["key"]) for start in project.starts()} == {("one", "s3cret")}
    assert "s3cret" not in done.stderr + json.dumps(done.report)
    [error] = project.run("json", "--mcp", "other", "--json").report["errors"]
    assert "Known here: shop." in error["fix"]


@every_agent
@pytest.mark.parametrize("broken", [True, False])
def test_settings_that_cannot_be_used(project: Project, broken: bool) -> None:
    file, _ = ENTRIES[project.command]
    place = project.folder / file
    place.parent.mkdir(exist_ok=True)
    behind_a_url = {
        "codex": "[mcp_servers.shop]\nurl = 'https://example.com'",
        "antigravity": '{"mcpServers": {"shop": {"serverUrl": "https://example.com"}}}',
        "opencode": '{"mcp": {"shop": {"type": "remote", "url": "https://example.com"}}}',
    }
    place.write_text("{" if broken else behind_a_url[project.command], encoding="utf-8")
    [error] = project.run("json", "--mcp", "shop", "--json").report["errors"]
    expected = f"{place.name} cannot be read" if broken else "not started by a command"
    assert expected in error["message"]


@every_agent
def test_without_the_agent(project: Project) -> None:
    command = [sys.executable, str(project.server)]
    done = project.run("json", "--json", "--", *command, PATH=str(project.home))
    assert "not installed" in done.report["errors"][0]["message"]
    assert not (project.folder / "started.jsonl").exists()


def test_a_name_with_unusual_characters_never_reaches_a_command_line() -> None:
    for agent in (AGENTS[name] for name in STAND_INS):
        with pytest.raises(SetupError, match="unusual characters"):
            agent.ask("question", None, ["list'&calc"])


def test_calls_are_told_apart_by_arguments_and_order() -> None:
    def call(started: int, ended: int | None, answer: Any, **given: Any) -> Call:
        return Call("orders", given, {}, started, ended, answer)

    one, two = call(0, 1, "a", n=1), call(2, 3, "b", n=2)
    assert pair([one, two], [("x", "orders", {"n": 2}), ("y", "orders", {"n": 1})]) == {
        "x": two,
        "y": one,
    }
    first, second = call(0, 1, "a"), call(2, 3, "b")
    ids = [("x", "orders", None), ("y", "orders", {})]
    assert pair([first, second], ids) == {"x": first, "y": second}
    # Both at once: nobody can say which answer belongs to which, unless they are the same.
    assert pair([call(0, 3, "a"), call(1, 2, "b")], ids) == {}
    assert len(pair([call(0, 3, "a"), call(1, 2, "a")], ids)) == 2
    assert pair([first], ids) == {}


def test_only_the_start_of_the_whole_result_proves_a_cut() -> None:
    rows = [{"order_id": n, "name": "Zoë"} for n in range(50)]
    answer = {"content": [{"type": "text", "text": json.dumps(rows)}]}
    printed = json.dumps(rows, indent=2, ensure_ascii=False)
    for text in (json.dumps(answer, separators=(",", ":"), ensure_ascii=False), json.dumps(rows)):
        assert codex._is_start(text[:200], answer)
    assert codex._is_start(printed[:200], {"structuredContent": rows, "content": []})
    assert not codex._is_start(json.dumps(rows[5:])[:200], answer)
    assert not codex._is_start("", answer)


@pytest.mark.parametrize("mode", ["request", "websocket", "title"])
def test_the_plugin_writes_down_what_opencode_sends(tmp_path: Path, mode: str) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("the plugin needs Node or OpenCode to run")
    log = tmp_path / "log.jsonl"
    plugin = opencode._PLUGIN.replace("LOG_FILE", json.dumps(str(log)))
    (tmp_path / "plugin.mjs").write_text(plugin, encoding="utf-8")
    body = {"messages": [{"role": "user", "content": "Zoë"}]}
    packed = base64.b64encode(gzip.compress(json.dumps(body).encode())).decode()
    frame = json.dumps(json.dumps(body))
    (tmp_path / "run.mjs").write_text(
        f"""
import plugin from "./plugin.mjs"
const hooks = {{}}
const domain = {{ hook: (name, run) => {{ hooks[name] = run }} }}
await plugin.setup({{ session: domain, tool: domain }})
const request = new Request("http://localhost", {{
  method: "POST", body: Buffer.from("{packed}", "base64"),
  headers: {{ "content-encoding": "gzip" }},
}})
const kind = "{mode}" === "title" ? "title" : "primary"
if ("{mode}" === "websocket") {{
  hooks["experimental.ws.send"]({{ kind, sessionID: "ses_1", frame: {frame} }})
}} else {{
  await hooks["http.request"]({{ kind, sessionID: "ses_1", request }})
  if ((await request.arrayBuffer()).byteLength === 0) throw new Error("the body is gone")
}}
hooks["execute.after"]({{ id: "call_1", tool: "shop_orders", input: {{}}, status: "completed" }})
""",
        encoding="utf-8",
    )
    subprocess.run([node, str(tmp_path / "run.mjs")], check=True, timeout=60)
    *requests, call = [json.loads(line) for line in log.read_text().splitlines()]
    assert call == {"call": "call_1", "tool": "shop_orders", "input": {}, "failed": False}
    assert [opencode._body(entry) for entry in requests] == ([] if mode == "title" else [body])
