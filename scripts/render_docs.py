"""Write every number, table, image and output in the README from something that was measured.

Sources: validation/results/results.json, the demo and the examples, which this script runs.

  python scripts/render_docs.py          update README.md and docs/images/
  python scripts/render_docs.py --check  exit with 1 if any of them is out of date
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import textwrap
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import drawing
from release import ROOT, outside, snippets

IMAGES = "docs/images"
RESULTS = ROOT / "validation" / "results" / "results.json"
CLAUDE = ROOT / "examples" / "claude_code"
GIF = ROOT / IMAGES / "claude-run.gif"
MCP_GIF = ROOT / IMAGES / "mcp-check.gif"


# Running the tool ------------------------------------------------------------------------------


def hollowtrace(*arguments: str, cwd: Path = ROOT, expect: int = 0, color: bool = False) -> str:
    environment = {k: v for k, v in os.environ.items() if k not in ("NO_COLOR", "FORCE_COLOR")}
    environment |= {"PYTHONUTF8": "1", "PYTHONPATH": str(ROOT), "COLUMNS": "88"}
    environment |= {"FORCE_COLOR": "1"} if color else {"NO_COLOR": "1"}
    command = [sys.executable, "-m", "hollowtrace", *arguments]
    done = subprocess.run(
        command, cwd=cwd, env=environment, capture_output=True, encoding="utf-8", check=False
    )
    if done.returncode != expect:
        sys.exit(f"{' '.join(arguments)} exited with {done.returncode}\n{done.stderr}")
    return done.stdout


def demo_image(part: str) -> str:
    """The demo as it looks in a terminal, up to the closing lines, which contain a duration."""
    output = hollowtrace("demo", part, color=True)
    lines = output.strip().splitlines()
    [ending] = [n for n, line in enumerate(lines) if "Every failure was found" in line]
    return drawing.terminal(f"hollowtrace demo {part}", "\n".join(lines[:ending]).rstrip())


def snippet_output(markdown: str, command: str) -> str:
    """What a check from the README prints when it finds its failure."""
    with outside() as folder:
        for name, code in snippets(markdown).items():
            (folder / name).write_text(code, encoding="utf-8")
        output = hollowtrace(*shlex.split(command)[1:], cwd=folder, expect=1).strip()
    return f"```text\n$ {command}\n{output}\n```"


def claude_output() -> str:
    """What was recorded when Claude Code ran with the row limit, and what the check says to it."""
    run = json.loads((CLAUDE / "recorded.json").read_text(encoding="utf-8"))
    command = "hollowtrace contextloss recorded.jsonl"
    output = hollowtrace(*command.split()[1:], cwd=CLAUDE, expect=1).strip()
    return (
        f"> {run['question']}\n>\n> **{run['model']}:** {run['answer']}\n\n"
        f"```text\n$ {command}\n{output}\n```\n\n"
        f"Recorded on {run['date']} with Claude Code {run['claude_code']}."
    )


def story() -> list[str]:
    """The same run for render_gif.py: setup, question, answer, command, output and ending."""
    run = json.loads((CLAUDE / "recorded.json").read_text(encoding="utf-8"))
    command = "hollowtrace contextloss recorded.jsonl"
    output = hollowtrace(*command.split()[1:], cwd=CLAUDE, expect=1, color=True).strip()
    answer = textwrap.fill(f"{run['model']}: {run['answer']}", 86).split(": ", 1)
    return [
        "\x1b[2mA shop tool returns 60 orders. A row limit lets only 20 through to Claude.\x1b[0m",
        textwrap.fill(run["question"], 84),
        f"\x1b[1m{answer[0]}:\x1b[0m {answer[1]}",
        command,
        output,
        "\x1b[32mThe right answer: 60 orders, 8 of them refunded.\x1b[0m",
    ]


def mcp_story() -> list[str]:
    """Run the same check before and after restoring the example tool's registered name."""
    source = (ROOT / "examples/coding_agents/shop_server.py").read_text(encoding="utf-8")
    args = ["mcp", "--require-tool", "list_orders", "--"]
    command = " ".join(["uvx", "hollowtrace", *args, "python", "server.py"])
    with outside() as folder:
        server = folder / "server.py"
        server.write_text(source.replace('"list_orders"', '"list_order"', 1), encoding="utf-8")
        failed = hollowtrace(*args, sys.executable, server.name, cwd=folder, expect=1, color=True)
        server.write_text(source, encoding="utf-8")
        passed = hollowtrace(*args, sys.executable, server.name, cwd=folder, color=True)
    return [command, failed.strip(), passed.strip()]


def fingerprint(parts: Sequence[str]) -> bytes:
    """Stored in the GIF as a comment, so that a check without Pillow can tell if it is old."""
    return hashlib.sha256("\n".join(parts).encode()).hexdigest().encode()


# Reading the results ---------------------------------------------------------------------------


class Results:
    """The recorded validation run, with the few questions the README asks of it."""

    def __init__(self, path: Path) -> None:
        self.data = json.loads(path.read_text(encoding="utf-8"))
        self.cases = {case["id"]: case for case in self.data["cases"]}

    def numbers(self, case_id: str, variant: str | None = None) -> dict[str, Any]:
        [run] = [run for run in self.cases[case_id]["runs"] if run["variant"] == variant]
        numbers: dict[str, Any] = run["numbers"]
        return numbers

    def package(self, case_id: str, name: str, variant: str | None = None) -> str:
        [run] = [run for run in self.cases[case_id]["runs"] if run["variant"] == variant]
        return f"{name} {run['environment']['packages'][name.lower()]}"

    def reports(self, case_id: str | None = None) -> tuple[int, int]:
        """How many whole reports matched word for word, and how many there were."""
        cases = [self.cases[case_id]] if case_id else self.cases.values()
        steps = [step for case in cases for run in case["runs"] for step in run["steps"]]
        checked = [step["passed"] for step in steps if step["is_report"]]
        return sum(checked), len(checked)

    def simulated(self, case_id: str) -> str:
        """Say how many of a case's reports come from a simulation, if any do."""
        steps = [s for run in self.cases[case_id]["runs"] for s in run["steps"] if s["is_report"]]
        count = sum(step["name"].startswith("simulated:") for step in steps)
        return f"<br>{len(steps) - count} native, {count} simulated" if count else ""

    def connections(self) -> int:
        steps = [s for case in self.cases.values() for run in case["runs"] for s in run["steps"]]
        return sum(s["observed"] for s in steps if s["name"] == "Outbound connection attempts")

    def outcomes(self) -> list[tuple[str, dict[str, Any]]]:
        return [
            (case["title"], loss)
            for case in self.cases.values()
            for run in case["runs"]
            for loss in run["numbers"].get("outcomes", ())
        ]


# Images ----------------------------------------------------------------------------------------


def images(results: Results) -> dict[str, tuple[str, str]]:
    """Every image as ``file name: (SVG, text alternative)``."""
    drawn = {
        "demo-contextloss.svg": (
            demo_image("contextloss"),
            "Terminal output: a query returns 100 orders, a limit keeps 40, and Hollowtrace "
            "reports that 60 records, including order 87, never reached the model request.",
        ),
        "demo-ghostmemory.svg": (
            demo_image("ghostmemory"),
            "Terminal output: a deleted memory is absent, then found again after an old backup "
            "is restored. With a deletion record it stays gone.",
        ),
    }
    for theme in drawing.THEMES:
        for name, draw in (
            ("results", _results_image),
            ("lost-records", _lost_records_image),
            ("mem0-timeline", _mem0_image),
        ):
            drawn[f"{name}-{theme.name}.svg"] = draw(results, theme)
    return drawn


def _results_image(results: Results, theme: drawing.Theme) -> tuple[str, str]:
    passed = [case["status"] for case in results.cases.values()].count("passed")
    matched, checked = results.reports()
    outcomes = [loss["still_correct"] for _, loss in results.outcomes()]
    numbers = (
        (f"{passed} of {len(results.cases)}", "public cases passed"),
        (f"{matched} of {checked}", "reports matched word for word"),
        (f"{sum(outcomes)} of {len(outcomes)}", "losses an outcome check misses"),
        (f"{results.connections()}", "outbound connections"),
    )
    alt = ", ".join(f"{value} {label}" for value, label in numbers)
    return drawing.tiles(numbers, theme, alt), alt


def _lost_records_image(results: Results, theme: drawing.Theme) -> tuple[str, str]:
    demo = json.loads(hollowtrace("demo", "contextloss", "--json"))
    [finding] = demo["runs"][0]["report"]["findings"]
    places = [re.search(r"\[(\d+)\]$", item["path"]) for item in finding["instances"]]
    chicago = results.numbers("chicago-311")
    summary, summary_without_ids = (loss["still_correct"] for loss in chicago["outcomes"])
    fastmcp = results.numbers("fastmcp-3717", "patched")
    cut = range(fastmcp["last_whole_order"] + 1, fastmcp["orders"] + 1)
    assert len(cut) == fastmcp["orders_lost"]
    assert chicago["records"] == fastmcp["orders"] == 100
    right = {True: "The summary was still right", False: "The summary was wrong"}
    error = fastmcp["errors"]["plain_client"]
    grids = (
        drawing.Grid(
            "Demo",
            "A row limit",
            {int(place[1]) + 1 for place in places if place},
            "orders",
            "The answer was wrong",
        ),
        drawing.Grid(
            "Chicago 311",
            "A dropped status",
            chicago["rows_without_status"],
            "statuses",
            right[summary],
        ),
        drawing.Grid(
            "Chicago 311",
            "A dropped ID",
            chicago["rows_without_id"],
            "IDs",
            right[summary_without_ids],
        ),
        drawing.Grid(
            results.package("fastmcp-3717", "FastMCP", "patched"),
            f"A limit of {fastmcp['limit_bytes']:,} bytes",
            cut,
            "orders",
            f"Client error: {error}" if error else "The call reported success",
        ),
    )
    alt = ". ".join(
        f"{g.source}, {g.cause.lower()}: {len(g.lost)} of 100 {g.what} lost. {g.outcome}"
        for g in grids
    )
    return drawing.lost_records(grids, theme, "Records that never reached the model"), f"{alt}."


def _mem0_image(results: Results, theme: drawing.Theme) -> tuple[str, str]:
    numbers = results.numbers("mem0-qdrant")
    broken, corrected = numbers["timeline_broken"], numbers["timeline_corrected"]

    def seen(steps: Sequence[dict[str, str]], memory: str) -> list[bool]:
        return [step[memory] == "found" for step in steps]

    unrelated = seen(corrected, "retained")
    assert seen(broken, "retained") == unrelated[: len(broken)]
    tracks = (
        drawing.Track("Deleted memory", "backup restored as it is", seen(broken, "target")),
        drawing.Track("Deleted memory", "deletion records applied", seen(corrected, "target")),
        drawing.Track("Unrelated memory", "in both runs", unrelated),
    )
    events = [step["event"] for step in corrected]
    title = f"{results.package('mem0-qdrant', 'Mem0ai')}: what a query finds after each event"
    alt = (
        f"The deleted memory is absent after '{events[3]}' and found again after "
        f"'{events[5]}'. With deletion records it stays absent, also after a second restore. The "
        "unrelated memory is found every time."
    )
    assert tracks[0].found == [True, True, True, False, False, True]
    assert tracks[1].found == [True, True, True, False, False, False, False, False]
    assert all(unrelated)
    return drawing.memory_timeline(events, tracks, theme, title), alt


# README sections -------------------------------------------------------------------------------


def sections(readme: str, results: Results, drawn: dict[str, tuple[str, str]]) -> dict[str, str]:
    orders = "hollowtrace contextloss check_orders.py:run"
    refund = "hollowtrace contextloss check_refund.py:run"
    summary = (
        'hollowtrace contextloss check_summary.py:run --fact order=A-1042 --fact "call=call me"'
    )
    store = "hollowtrace ghostmemory check_memory.py:Store --scenario backup-restore"
    return {
        "demo-contextloss": _image("demo-contextloss.svg", drawn),
        "demo-ghostmemory": _image("demo-ghostmemory.svg", drawn),
        "contextloss-output": snippet_output(readme, orders),
        "claude-output": claude_output(),
        "summary-output": snippet_output(readme, summary),
        "actionloss-output": snippet_output(readme, refund),
        "ghostmemory-output": snippet_output(readme, store),
        "results-image": _themed("results", drawn),
        "results-origin": (
            f"Recorded on {results.data['date']} with Hollowtrace {results.data['hollowtrace']} "
            f"on {results.data['system']}."
        ),
        "results-table": _cases_table(results),
        "lost-records": _themed("lost-records", drawn),
        "outcomes": _outcomes(results),
        "mem0-timeline": _themed("mem0-timeline", drawn),
        "longmemeval": _longmemeval_table(results),
        "mem0-reset": _reset_table(results),
        "fastmcp": _fastmcp_table(results),
    }


def _image(name: str, drawn: dict[str, tuple[str, str]]) -> str:
    return f'<img src="{IMAGES}/{name}" alt="{drawn[name][1]}">'


def _themed(name: str, drawn: dict[str, tuple[str, str]]) -> str:
    return (
        "<picture>\n"
        f'  <source media="(prefers-color-scheme: dark)" srcset="{IMAGES}/{name}-dark.svg">\n'
        f'  <img src="{IMAGES}/{name}-light.svg" alt="{drawn[f"{name}-light.svg"][1]}">\n'
        "</picture>"
    )


def _table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


def _cases_table(results: Results) -> str:
    chicago = results.numbers("chicago-311")
    tau, bfcl = results.numbers("tau2-bench"), results.numbers("bfcl")
    long = results.numbers("longmemeval-v2")
    fastmcp = results.numbers("fastmcp-3717", "patched")
    reset, patched = (
        results.numbers("mem0-6411", v)["native"]["after reset"] for v in ("affected", "patched")
    )
    lost_fields = [loss["lost"].partition(" ")[0] for loss in tau["outcomes"]]
    revived = [name for name, row in long["broken"].items() if row["revived"]]
    stayed = [name for name, row in long["broken"].items() if row["persisted"]]

    def rows(numbers: Sequence[int]) -> str:
        return f"{', '.join(map(str, numbers[:-1]))} and {numbers[-1]}"

    told = {
        "chicago-311": (
            f"{chicago['records']} real service requests. Two runs, each losing one field from a "
            "few rows",
            f"The status of rows {rows(chicago['rows_without_status'])}, the ID of rows "
            f"{rows(chicago['rows_without_id'])}, and nothing else",
        ),
        "tau2-bench": (
            f"{tau['tasks']} tasks in the real simulators, {tau['tool_results']} tool results. One "
            "field lost per task",
            f"{', '.join(lost_fields[:-1])} and {lost_fields[-1]}, each in the right call",
        ),
        "bfcl": (
            f"{bfcl['tasks']} conversations, {bfcl['turns']} turns, {bfcl['tool_results']} tool "
            f"results of {bfcl['smallest_result']} to {bfcl['largest_result']:,} characters. One "
            "cut in half, one missing later",
            "The right turn, tool and call ID. Repeated calls to the same tool stayed clean",
        ),
        "longmemeval-v2": (
            f"{long['real_sessions']} real sessions and {long['copies_with_secrets']} copies with "
            f"a planted secret, {long['characters']:,} characters, in a SQLite store of ours",
            f"The deleted secret never left the {_spoken(stayed)} and came back with "
            f"{_spoken(revived)}",
        ),
        "mem0-qdrant": (
            "The real libraries on disk. A backup from before the deletion is restored",
            "The deleted memory came back with the backup",
        ),
        "fastmcp-3717": (
            f"The real server, limiter and client, before and after the fix. {fastmcp['orders']} "
            f"orders, {fastmcp['limit_bytes']:,} bytes allowed",
            f"Before: a failed call, never a delivery. After: {fastmcp['orders_lost']} orders and "
            "two fields missing from the cut text",
        ),
        "mem0-6411": (
            "The real library before and after the fix. `Memory.reset()` while a database file is "
            "open",
            f"Before: {reset['found_by_search']} of 2 memories still found. After: "
            f"{patched['found_by_search'] or 'none'}",
        ),
    }
    lines = []
    for case_id, case in results.cases.items():
        matched, checked = results.reports(case_id)
        kind = case["ran_as"].partition(":")[0]
        sign = "✓" if case["status"] == "passed" else "✗"
        lines.append(
            [
                f"**{case['title']}**<br>{case['detector']}, {kind.lower()}",
                *told[case_id],
                f"{sign} {matched} of {checked}{results.simulated(case_id)}",
            ]
        )
    return _table(("Case", "What ran", "What Hollowtrace reported", "Reports as expected"), lines)


def _spoken(scenarios: Sequence[str]) -> str:
    names = {
        "derived-summary": "summary",
        "backup-restore": "the restored backup",
        "delayed-update": "the delayed update",
    }
    return " and ".join(names[scenario] for scenario in scenarios)


def _outcomes(results: Results) -> str:
    outcomes = results.outcomes()
    right = sum(loss["still_correct"] for _, loss in outcomes)
    text = (
        f"In {len(outcomes)} runs with missing data we also checked the agent's final result. In "
        f"{right} of them it was still correct. Such a loss waits for the question that needs it. "
        f"Hollowtrace reported all {len(outcomes)}."
    )
    table = _table(
        ("Case", "Lost on the way", "Outcome judged by", "Outcome"),
        [
            [
                title,
                loss["lost"],
                loss["judged_by"],
                "**still correct**" if loss["still_correct"] else "wrong",
            ]
            for title, loss in outcomes
        ],
    )
    return f"{text}\n\n{table}"


def _longmemeval_table(results: Results) -> str:
    numbers = results.numbers("longmemeval-v2")

    def said(row: dict[str, bool | None]) -> str:
        if row["persisted"]:
            return "✗ never left"
        return "✗ came back" if row["revived"] else "✓ stays deleted"

    names = {
        "derived-summary": "A summary was made from the memory",
        "backup-restore": "An old backup is restored",
        "delayed-update": "An old update arrives late",
    }
    kept = {True: "✓ kept", False: "✗ lost"}
    return _table(
        ("Scenario", "Deletions ignored", "Deletions honored", "Unrelated memory"),
        [
            [
                names[scenario],
                said(broken),
                said(numbers["corrected"][scenario]),
                kept[broken["retained"] and numbers["corrected"][scenario]["retained"]],
            ]
            for scenario, broken in numbers["broken"].items()
        ],
    )


def _reset_table(results: Results) -> str:
    rows = []
    for variant in ("affected", "patched"):
        native = results.numbers("mem0-6411", variant)["native"]
        for moment in ("after reset", "after reopening"):
            seen = native[moment]
            rows.append(
                [
                    results.package("mem0-6411", "mem0ai", variant),
                    moment.capitalize().replace("reset", "`reset()`"),
                    str(seen["history"]),
                    f"{seen['found_by_search']} of {native['stored']}",
                ]
            )
    head = ("Version", "Moment", "Entries in Mem0's history", "Memories a search still finds")
    return _table(head, rows)


def _fastmcp_table(results: Results) -> str:
    said = {
        None: "Accepts the cut text",
        "server: no structured result": "Error from the server",
        "client: no structured result": "Error from the client's own validation",
    }
    lost = results.numbers("fastmcp-3717", "patched")["orders_lost"]
    rows = []
    for variant in ("affected", "patched"):
        errors = results.numbers("fastmcp-3717", variant)["errors"]
        for client, name in (("validating_client", "Validates"), ("plain_client", "Does not")):
            delivered = errors[client] is None
            rows.append(
                [
                    results.package("fastmcp-3717", "fastmcp", variant),
                    name,
                    said[errors[client]],
                    f"✗ {lost} orders missing" if delivered else "? failed call, nothing delivered",
                ]
            )
    return _table(("Version", "Client checks the output schema", "Result", "Hollowtrace"), rows)


# Files -----------------------------------------------------------------------------------------


def fill(text: str, filled: dict[str, str]) -> str:
    """Replace what is between the markers of each section."""
    for name, content in filled.items():
        pattern = rf"(<!-- generated: {name} -->\n).*?(<!-- end -->)"
        replaced, count = re.subn(
            pattern, lambda m, content=content: f"{m[1]}{content}\n{m[2]}", text, flags=re.DOTALL
        )
        if count != 1:
            sys.exit(f"README.md needs exactly one section named {name}, found {count}")
        text = replaced
    if unknown := set(re.findall(r"<!-- generated: (\S+) -->", text)) - set(filled):
        sys.exit(f"nothing generates {sorted(unknown)}")
    return text


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--check", action="store_true", help="change nothing, only compare")
    check = parser.parse_args().check

    results = Results(RESULTS)
    drawn = images(results)
    readme = ROOT / "README.md"
    wanted = {ROOT / IMAGES / name: svg for name, (svg, _) in drawn.items()}
    text = readme.read_text(encoding="utf-8")
    wanted[readme] = fill(text, sections(text, results, drawn))
    stale = [
        path
        for path, content in wanted.items()
        if not path.exists() or path.read_text(encoding="utf-8") != content
    ]
    for path in stale:
        name = path.relative_to(ROOT).as_posix()
        if check:
            print(f"out of date: {name}. Run python scripts/render_docs.py")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(wanted[path], encoding="utf-8", newline="\n")
            print(f"wrote {name}")
    recordings = [(GIF, story()), (MCP_GIF, mcp_story())]
    outdated = [
        path
        for path, parts in recordings
        if not path.exists() or fingerprint(parts) not in path.read_bytes()
    ]
    for path in outdated:
        print(f"out of date: {IMAGES}/{path.name}. Run python scripts/render_gif.py")
    if not stale and not outdated:
        print(f"   {len(wanted) + len(recordings)} files are up to date")
    return int(check and bool(stale or outdated))


if __name__ == "__main__":
    raise SystemExit(main())
