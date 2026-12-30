"""The ``hollowtrace`` command.

Exit codes: 0 clean, 1 confirmed violation, 2 invalid input or incomplete run.
Reports go to stdout. Everything else, including output from your own code, goes to stderr.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import traceback
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, NoReturn

from hollowtrace import __version__, github
from hollowtrace.agents import AGENTS
from hollowtrace.agents.common import Agent, check_answer, find_program
from hollowtrace.agents.servers import Server, SetupError, allowed_tools, list_tools
from hollowtrace.contextloss import (
    Allow,
    ContextPolicy,
    ContextRecorder,
    Fact,
    PolicyError,
    TraceError,
    check_events,
    load_policy,
    read_trace,
)
from hollowtrace.contextloss.requests import read_request
from hollowtrace.ghostmemory import DEFAULT_SCENARIOS, SCENARIOS, check_memory
from hollowtrace.mcp import check_server
from hollowtrace.render import render
from hollowtrace.report import EXIT_INCOMPLETE, Problem, Report
from hollowtrace.targets import TargetError, call_target, describe_error, load_target, split_target
from hollowtrace.terminal import Terminal, printable

_EXIT_CODES = "exit codes: 0 clean, 1 confirmed violation, 2 invalid input or incomplete run"


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the command line and return the exit code."""
    parser = _parser()
    given, server_command = _split_command(sys.argv[1:] if arguments is None else arguments)
    options = parser.parse_args(given)
    options.server_command = server_command
    if options.command is None:
        parser.print_help(sys.stderr)
        return EXIT_INCOMPLETE
    try:
        return int(options.run(options))
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as error:
        # Python would exit with 1 here, which CI would read as a confirmed violation.
        _debug(options, error)
        print(
            f"hollowtrace hit an internal error ({type(error).__name__}). This is a bug in "
            "Hollowtrace, not a finding. Rerun with --debug for a traceback.",
            file=sys.stderr,
        )
        return EXIT_INCOMPLETE


def _split_command(arguments: Sequence[str]) -> tuple[list[str], list[str]]:
    """Take off the command of an MCP server, which may have options that look like ours."""
    given = [*arguments]
    if not given or given[0] not in (*AGENTS, "mcp") or "--" not in given:
        return given, []
    end = given.index("--")
    return given[:end], given[end + 1 :]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hollowtrace",
        description="Find what your AI agent lost, and what it should have forgotten.",
        epilog=f"start here: hollowtrace demo\n{_EXIT_CODES}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"hollowtrace {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND", title="commands")
    _add_demo(commands)
    _add_contextloss(commands)
    mcp = commands.add_parser(
        "mcp",
        help="check an MCP server's tool list without calling tools",
        usage="%(prog)s [options] -- COMMAND ...",
        description="Inspect a trusted stdio server without calling tools or using an agent.",
        epilog=f"example: hollowtrace mcp --require-tool search -- python server.py\n{_EXIT_CODES}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    mcp.add_argument(
        "--require-tool",
        action="append",
        default=[],
        metavar="NAME",
        help="fail if this tool is missing (repeatable)",
    )
    mcp.add_argument(
        "--timeout", type=int, default=60, help="discovery limit in seconds (default 60)"
    )
    _add_output(mcp)
    mcp.set_defaults(run=_run_mcp)
    for name, agent in AGENTS.items():
        _add_agent(commands, name, agent)
    _add_ghostmemory(commands)
    return parser


def _add_demo(commands: Any) -> None:
    demo = commands.add_parser(
        "demo",
        help="see both failures and both fixes on synthetic data",
        description="Reproduce both failures on synthetic data, then show the fixes hold.\n"
        "Runs locally in about a second. No account, model, or network needed.",
        epilog="exit codes: 0 every expected failure and fix was observed, 2 otherwise",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    demo.add_argument(
        "part", nargs="?", choices=["contextloss", "ghostmemory"], help="show only one of them"
    )
    demo.add_argument("--json", action="store_true", help="print the underlying reports as JSON")
    demo.set_defaults(run=_run_demo)


def _add_contextloss(commands: Any) -> None:
    check = commands.add_parser(
        "contextloss",
        help="find what was dropped between a tool and the model, in both directions",
        description="Compare what a tool returned with what the next model request carried, and\n"
        "the arguments that the model gave with those that a wrapped tool received.",
        epilog=f"""examples:
  hollowtrace contextloss agent_check.py:run --key orders=order_id
  hollowtrace contextloss saved.trace.jsonl --json
  hollowtrace contextloss --result result.json --request request.json

{_EXIT_CODES}""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    check.add_argument(
        "target",
        nargs="?",
        metavar="TARGET",
        help="a function that runs your agent with a recorder (file.py:function), "
        "or a saved trace file",
    )
    pair = check.add_argument_group("compare one saved pair instead")
    pair.add_argument("--result", type=Path, metavar="FILE", help="the raw tool result as JSON")
    pair.add_argument("--request", type=Path, metavar="FILE", help="the model request body as JSON")
    pair.add_argument("--call-id", metavar="ID", help="needed if the request has several outputs")
    _add_policy(check)
    check.add_argument(
        "--fact",
        action="append",
        default=[],
        metavar="NAME=TEXT",
        help="this text must stay when the history of a conversation gets shorter, for example "
        "'order=A-1042'; repeat it with the same name for other wordings that will do",
    )
    _add_output(check)
    check.set_defaults(run=_run_contextloss)


# What each command compares, for its help. The guide has the details.
_COMPARES = {
    "claude": """what the
server returned with what the model received. This uses your Claude account.""",
    "codex": """what the
server returned with what the script of the model received and what it printed.
This uses your ChatGPT or OpenAI account.""",
    "antigravity": """what the
server returned with what Antigravity received. Its model requests are not visible.
This uses your Google account.""",
    "opencode": """what the
server returned with what the model received. This uses the model and the account
that OpenCode is set up for.""",
}


def _add_agent(commands: Any, name: str, agent: Agent) -> None:
    check = commands.add_parser(
        name,
        help=f"ask {agent.title} a question, and check what it received from your MCP server",
        usage="%(prog)s QUESTION (--mcp NAME | -- COMMAND ...) [options]",
        description=f"Run your own {agent.title} once with one MCP server, and compare "
        + _COMPARES[name],
        epilog=f"""examples:
  hollowtrace {name} "How many orders are open?" --mcp shop
  hollowtrace {name} "How many orders are open?" --tool list_orders -- python server.py

Rows that get lost inside the server are not seen. Wrap the function for that:
https://github.com/npyrz/hollowtrace/blob/master/docs/integration.md

{_EXIT_CODES}""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    check.add_argument("question", metavar="QUESTION", help=f"what to ask {agent.name}")
    check.add_argument("--mcp", metavar="NAME", help=f"a server from {agent.where}")
    check.add_argument(
        "--tool",
        action="append",
        default=[],
        metavar="NAME",
        help=f"let {agent.name} use this tool; repeat for more. Without it, {agent.name} may use "
        "the tools that the server marks as read-only",
    )
    default = agent.model or f"the one that {agent.title} chooses"
    check.add_argument("--model", default=agent.model, metavar="NAME", help=f"default: {default}")
    check.add_argument(
        "--timeout",
        type=float,
        default=300,
        metavar="SECONDS",
        help=f"stop {agent.title} after this time, by default 300",
    )
    _add_policy(check)
    _add_output(check)
    check.set_defaults(run=_run_agent)


def _add_policy(check: argparse.ArgumentParser) -> None:
    policy = check.add_argument_group("policy")
    policy.add_argument(
        "--key",
        action="append",
        default=[],
        metavar="PATH=FIELD",
        help="match records by this field, for example orders=order_id "
        "(use FIELD,FIELD for a combined key)",
    )
    policy.add_argument(
        "--allow",
        action="append",
        default=[],
        metavar="PATH",
        help="accept that this field is missing, for example 'orders[*].internal_note'",
    )
    policy.add_argument(
        "--history",
        choices=["paired", "all", "first"],
        help="how long results must stay in later requests: while their call is present "
        "(paired, the default), always (all), or only in the first request (first)",
    )
    policy.add_argument(
        "--ignore-uncaptured",
        action="store_true",
        help="accept tool outputs whose raw result was not recorded",
    )
    policy.add_argument(
        "--config", type=Path, metavar="FILE", help="read the [contextloss] table of a TOML file"
    )
    check.add_argument(
        "--show-keys",
        action="store_true",
        help="print record keys such as order numbers; they come from your data",
    )


def _add_ghostmemory(commands: Any) -> None:
    check = commands.add_parser(
        "ghostmemory",
        help="check that deleted memories stay deleted",
        description="Delete a synthetic memory through your store, then look for it after a\n"
        "summary, a restored backup and a delayed update. Uses fresh temporary files only.",
        epilog=f"""example:
  hollowtrace ghostmemory my_store.py:open_store

{_EXIT_CODES}""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    check.add_argument(
        "target", metavar="TARGET", help="a function that opens your store (file.py:function)"
    )
    check.add_argument(
        "--scenario",
        action="append",
        choices=SCENARIOS,
        metavar="NAME",
        help=f"run only this scenario; repeat for more. One of {', '.join(SCENARIOS)}. "
        f"Without it: {', '.join(DEFAULT_SCENARIOS)}",
    )
    check.add_argument(
        "--work-dir", type=Path, metavar="DIR", help="create the test files in this new directory"
    )
    check.add_argument(
        "--keep-files", action="store_true", help="keep the test files for debugging"
    )
    _add_output(check)
    check.set_defaults(run=_run_ghostmemory)


def _add_output(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", help="print the report as versioned JSON")
    parser.add_argument(
        "--github-summary",
        action="store_true",
        help="in GitHub Actions, also show the result on the page of the run, without any values",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="print full tracebacks from your code to stderr; they may contain raw data",
    )


def _run_demo(options: argparse.Namespace) -> int:
    from hollowtrace.demo.tour import run_demo

    installed = Path(sys.argv[0]).name != "__main__.py"
    command = "hollowtrace" if installed else "python -m hollowtrace"
    return run_demo(options.part, as_json=options.json, stream=sys.stdout, command=command)


def _run_contextloss(options: argparse.Namespace) -> int:
    target = options.target or "saved pair"
    try:
        policy = _policy(options)
    except PolicyError as error:
        return _refuse(options, "contextloss", target, "invalid-policy", str(error))
    pair = options.result is not None or options.request is not None
    if pair == (options.target is not None):
        return _refuse(
            options,
            "contextloss",
            target,
            "invalid-input",
            "Give either a TARGET or both --result and --request",
        )
    try:
        if pair:
            report = _check_pair(options, policy)
        elif split_target(options.target) or options.target.endswith(".py"):
            report = _check_function(options, policy)
        else:
            report = check_events(read_trace(Path(options.target)), policy, target=target)
    except TraceError as error:
        return _refuse(
            options, "contextloss", target, "invalid-trace", f"Cannot use this trace: {error}"
        )
    except TargetError as error:
        _debug(options, error.cause)
        return _refuse(options, "contextloss", target, "invalid-target", f"Cannot run it: {error}")
    return _finish(options, report)


def _run_mcp(options: argparse.Namespace) -> int:
    command = options.server_command
    if not command or not command[0]:
        return _refuse(
            options,
            "mcp",
            "stdio",
            "invalid-input",
            "Give the server command after --, as in -- python server.py",
        )
    if not 1 <= options.timeout <= 86400 or not all(options.require_tool):
        return _refuse(
            options,
            "mcp",
            "stdio",
            "invalid-input",
            "Use a timeout of 1 to 86400 seconds and nonempty tool names.",
        )
    server = Server("stdio", command[0], tuple(command[1:]))
    return _finish(options, check_server(server, options.require_tool, options.timeout))


def _run_agent(options: argparse.Namespace) -> int:
    name = options.command
    agent = AGENTS[name]
    target = f"{name} with {options.mcp or 'an MCP server'}"
    try:
        policy = _policy(options)
        if policy.facts:
            raise PolicyError("facts need a long conversation, and this command asks one question")
    except PolicyError as error:
        return _refuse(options, "contextloss", target, "invalid-policy", str(error), name)
    command = options.server_command
    if bool(command) == (options.mcp is not None):
        message = "Give either --mcp NAME, or -- and the command that starts the MCP server"
        return _refuse(options, "contextloss", target, "invalid-input", message, name)
    try:
        if command:
            server = Server("server", command[0], tuple(command[1:]))
        else:
            server = agent.find_server(options.mcp)
        find_program(agent)  # before anything is started
        _say(f"Starting {server.name} with {Path(server.command).name}, from {server.source}")
        tools = allowed_tools(list_tools(server), options.tool, agent.name)
        model = f" ({options.model})" if options.model else ""
        _say(f"Asking {agent.title}{model}, which may use {', '.join(tools)}")
        answer = agent.ask(
            options.question,
            server,
            tools,
            model=options.model,
            timeout=options.timeout,
            show_errors=options.debug,
        )
    except SetupError as error:
        problem = Problem("invalid-target", str(error), error.fix)
        return _finish(options, Report("contextloss", target, errors=(problem,)))
    who = agent.name[0].upper() + agent.name[1:]
    _say(f"{who} answered: {answer.text}")
    for tool in answer.denied:
        _say(f"{who} also wanted to use {tool}. Allow it with --tool {tool}")
    if agent.half:
        for tool in answer.two_versions:
            _say(
                f"{tool} returned structured data and a text that says something else. "
                f"{agent.title} gives the model only the {agent.half}, so only that was compared"
            )
    sys.stderr.flush()
    return _finish(options, check_answer(answer, policy, target, agent))


def _say(text: str) -> None:
    print(printable(text), file=sys.stderr)


def _check_function(options: argparse.Namespace, policy: ContextPolicy) -> Report:
    """Run the agent with a recorder. Its own prints go to stderr so stdout stays a report."""
    recorder = ContextRecorder()
    failure: Problem | None = None
    with contextlib.redirect_stdout(sys.stderr):
        function = load_target(options.target)
        try:
            call_target(function, recorder)
        except (Exception, SystemExit) as error:
            _debug(options, error)
            failure = Problem(
                "target-error",
                f"Your function raised {describe_error(error)}",
                "Fix the error, or rerun with --debug to see the full traceback.",
            )
    report = recorder.check(policy, target=options.target)
    return replace(report, errors=(failure, *report.errors)) if failure else report


def _check_pair(options: argparse.Namespace, policy: ContextPolicy) -> Report:
    if options.result is None or options.request is None:
        raise TraceError("both --result and --request are needed")
    recorder = ContextRecorder()
    body = _read_json(options.request)
    view = read_request(body)
    call_ids = sorted({output.call_id for output in view.outputs}) if view else []
    call_id = options.call_id
    if call_id is None:
        if len(call_ids) > 1:
            raise TraceError(
                f"the request has {len(call_ids)} tool outputs, so choose one with --call-id"
            )
        call_id = call_ids[0] if call_ids else "call"
    tool = options.result.stem
    names = {name for name, _ in view.loose_outputs if name} if view and not call_ids else set()
    if len(names) == 1:  # no IDs, as with Ollama, so the name has to match
        [tool] = names
    recorder.tool_result(call_id, _read_json(options.result), tool=tool)
    recorder.request(body)
    # Only one result was given, so the request's other outputs are out of scope here.
    return recorder.check(replace(policy, ignore_uncaptured=True), target=options.request.name)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise TraceError(f"{path.name} cannot be read ({type(error).__name__})") from None
    except (ValueError, RecursionError):
        raise TraceError(f"{path.name} is not valid UTF-8 JSON") from None


def _policy(options: argparse.Namespace) -> ContextPolicy:
    """Combine a config file with command-line settings. The command line wins."""
    base = load_policy(options.config) if options.config else ContextPolicy()
    keys = dict(base.keys)
    for text in options.key:
        path, separator, names = text.rpartition("=")
        if not separator or not path or not names:
            raise PolicyError(f"--key {text} should look like orders=order_id")
        keys[path] = [name.strip() for name in names.split(",")]
    facts = {fact.name: fact for fact in base.facts}
    given: dict[str, list[str]] = {}
    for text in getattr(options, "fact", ()):
        name, separator, wording = text.partition("=")
        if not separator:
            raise PolicyError("--fact should look like order=A-1042")
        given.setdefault(name.strip(), []).append(wording)
    facts |= {name: Fact(name, wordings) for name, wordings in given.items()}
    allow = [Allow(path, reason="allowed on the command line") for path in options.allow]
    return ContextPolicy(
        keys=keys,
        allow=(*base.allow, *allow),
        history=options.history or base.history,
        ignore_uncaptured=options.ignore_uncaptured or base.ignore_uncaptured,
        facts=tuple(facts.values()),
    )


def _run_ghostmemory(options: argparse.Namespace) -> int:
    try:
        with contextlib.redirect_stdout(sys.stderr):
            open_store = load_target(options.target)
            report = check_memory(
                open_store,
                scenarios=options.scenario or DEFAULT_SCENARIOS,
                work_dir=options.work_dir,
                keep_files=options.keep_files,
                target=options.target,
                on_error=lambda error: _debug(options, error),
            )
    except TargetError as error:
        _debug(options, error.cause)
        return _refuse(
            options, "ghostmemory", options.target, "invalid-target", f"Cannot run it: {error}"
        )
    if options.keep_files and "work_dir" in report.details:
        print(f"test files kept in {report.details['work_dir']}", file=sys.stderr)
    return _finish(options, report)


def _refuse(
    options: argparse.Namespace,
    check: str,
    target: str,
    code: str,
    message: str,
    command: str | None = None,
) -> int:
    """Report unusable input in the same format as any other result."""
    fix = f"See hollowtrace {command or check} --help."
    return _finish(options, Report(check, target, errors=(Problem(code, message, fix),)))


def _finish(options: argparse.Namespace, report: Report) -> int:
    show_keys = getattr(options, "show_keys", False)
    if options.json:
        print(report.to_json(show_keys=show_keys))
    else:
        print(render(report, Terminal.for_stream(sys.stdout), show_keys=show_keys), end="")
    if options.github_summary:
        _show_on_github(report)
    return report.exit_code


def _show_on_github(report: Report) -> None:
    """Never changes the result of the check. GitHub reads commands from stderr as well."""
    try:
        if not github.write_summary(report):
            print("--github-summary has no effect outside of GitHub Actions", file=sys.stderr)
            return
    except OSError as error:
        print(f"the GitHub summary was not written ({type(error).__name__})", file=sys.stderr)
    if command := github.annotation(report):
        sys.stdout.flush()
        print(command, file=sys.stderr)


def _debug(options: argparse.Namespace, error: BaseException | None) -> None:
    if getattr(options, "debug", False) and error is not None:
        traceback.print_exception(error, file=sys.stderr)


def run() -> NoReturn:
    """Entry point for ``python -m hollowtrace``."""
    raise SystemExit(main())
