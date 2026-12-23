"""Run the seven public validation cases against an installed build of Hollowtrace.

Run ``python validation/prepare.py`` first. Every case then runs in its own pinned environment,
in a directory outside this repository, with outbound connections blocked. A case that cannot
run is reported as incomplete and makes the exit code nonzero. Nothing is skipped quietly.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import prepare

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RECORDED = HERE / "results"
LATEST = prepare.WORK / "results"

# Everything a child process gets to see. API keys and tokens of the caller are not among it.
PASSED_ON = ("PATH", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "TEMP", "TMP", "TMPDIR")


@dataclass(frozen=True)
class Spec:
    """One case: what it runs, where, and how it must be described."""

    case_id: str
    title: str
    detector: str
    script: str
    environments: tuple[str, ...]
    sources: tuple[str, ...]
    ran_as: str
    expectation: str

    @property
    def command(self) -> str:
        return f"python validation/run.py {self.case_id}"

    @property
    def revisions(self) -> list[str]:
        """What was tested, precisely enough to fetch it again."""
        manifest = prepare.manifest()
        pinned = [
            f"{name} {manifest['sources'][name]['revision'][:12]}"
            if "files" in manifest["sources"][name]
            else f"{name}, {manifest['sources'][name]['revision']}"
            for name in self.sources
        ]
        packages = [
            package
            for name in self.environments
            for package in manifest["environments"][name].get("packages", [])
        ]
        return pinned + packages


CASES = (
    Spec(
        "chicago-311",
        "Chicago 311 Open Data",
        "ContextLoss",
        "chicago_311.py",
        ("benchmarks",),
        ("chicago-311",),
        "Adapted: 100 real rows, synthetic request IDs, local agent, real OpenAI SDK",
        "Exactly the 3 lost statuses and 2 lost IDs, even when the summary stays correct",
    ),
    Spec(
        "tau2-bench",
        "τ²-Bench",
        "ContextLoss",
        "tau2_bench.py",
        ("benchmarks",),
        ("tau2-bench",),
        "Adapted: upstream simulators and databases, scripted agent, real OpenAI SDK",
        "The lost booking, refund and plan field, whether or not the task still succeeds",
    ),
    Spec(
        "bfcl",
        "Berkeley Function Calling Leaderboard",
        "ContextLoss",
        "bfcl.py",
        ("benchmarks",),
        ("bfcl",),
        "Adapted: upstream tools and reference calls, scripted agent, real OpenAI SDK",
        "The right turn, tool and call ID. Repeated calls to the same tool stay clean",
    ),
    Spec(
        "longmemeval-v2",
        "LongMemEval-V2",
        "GhostMemory",
        "longmemeval_v2.py",
        ("benchmarks",),
        ("longmemeval-v2", "longmemeval-v2-code"),
        "Adapted: real sessions and question format, synthetic secrets, our own SQLite store",
        "One persistence and two revivals, then none once deletions are honored",
    ),
    Spec(
        "mem0-qdrant",
        "Mem0 with local Qdrant",
        "GhostMemory",
        "mem0_qdrant.py",
        ("mem0-patched",),
        (),
        "Native: real libraries on disk, synthetic memories, deterministic embeddings",
        "Revival after a stale backup, then none with deletion records",
    ),
    Spec(
        "fastmcp-3717",
        "FastMCP issue #3717",
        "ContextLoss",
        "fastmcp_3717.py",
        ("fastmcp-affected", "fastmcp-patched"),
        (),
        "Native reproduction: real server, middleware and client in both versions",
        "A failed call is never a delivery. Delivered cut text is a loss",
    ),
    Spec(
        "mem0-6411",
        "Mem0 issue #6411",
        "GhostMemory",
        "mem0_6411.py",
        ("mem0-affected", "mem0-patched"),
        (),
        "Native reproduction, plus a controlled simulation of the filesystem condition",
        "Memories outlive reset() in 2.0.12 and are gone in 2.0.13",
    ),
)


def not_ready(spec: Spec) -> list[str]:
    """Everything that keeps this case from running."""
    problems = [
        f"environment {name} is not built"
        for name in spec.environments
        if not prepare.environment_ready(name)
    ]
    for name in spec.sources:
        if "files" in prepare.manifest()["sources"][name] and prepare.missing_files(name):
            problems.append(f"source {name} is missing or does not match its checksum")
    return problems


def build_wheel(into: Path) -> Path:
    command = [sys.executable, "-m", "build", "--wheel", "--no-isolation", "--outdir", str(into)]
    subprocess.run([*command, str(ROOT)], check=True, capture_output=True)
    return next(into.glob("*.whl"))


def install(wheel: Path, environment: str) -> None:
    pip = [str(prepare.python_of(environment)), "-m", "pip", "--disable-pip-version-check"]
    options = ["install", "-q", "--no-index", "--no-deps", "--force-reinstall"]
    subprocess.run([*pip, *options, str(wheel)], check=True)


def run_case(spec: Spec, outside: Path) -> dict[str, Any]:
    """Run a case in each of its environments and merge what came back."""
    runs = []
    for name in spec.environments:
        out = outside / f"{spec.case_id}-{name}.json"
        workdir = outside / f"cwd-{spec.case_id}-{name}"
        workdir.mkdir()
        command = [str(prepare.python_of(name)), "-E", "-s", str(HERE / "cases" / spec.script)]
        command += ["--live", str(prepare.SOURCES), "--out", str(out)]
        if len(spec.environments) > 1:
            command += ["--variant", name.rpartition("-")[2]]
        environment = {key: os.environ[key] for key in PASSED_ON if key in os.environ}
        environment |= {"PYTHONUTF8": "1", "HOME": str(workdir), "USERPROFILE": str(workdir)}
        done = subprocess.run(
            command,
            cwd=workdir,
            env=environment,
            capture_output=True,
            encoding="utf-8",
            check=False,
        )
        if not out.exists():
            print(done.stderr[-2_000:], file=sys.stderr)
            return incomplete(spec, [f"the case script stopped with exit code {done.returncode}"])
        result = json.loads(out.read_text(encoding="utf-8"))
        if result["crashed_with"]:
            print(done.stderr[-2_000:], file=sys.stderr)
        runs.append(result)
    return {
        **describe(spec),
        "status": "passed" if all(run["passed"] for run in runs) else "failed",
        "reasons": [f"crashed with {r['crashed_with']}" for r in runs if r["crashed_with"]],
        "runs": runs,
    }


def describe(spec: Spec) -> dict[str, Any]:
    return {
        "id": spec.case_id,
        "title": spec.title,
        "detector": spec.detector,
        "ran_as": spec.ran_as,
        "expectation": spec.expectation,
        "revisions": spec.revisions,
        "command": spec.command,
    }


def incomplete(spec: Spec, reasons: list[str]) -> dict[str, Any]:
    return {**describe(spec), "status": "incomplete", "reasons": reasons, "runs": []}


def tally(case: dict[str, Any], kind: str) -> str:
    """How many Hollowtrace reports of one kind matched word for word, such as ``3/3``."""
    steps = [
        step
        for run in case["runs"]
        for step in run["steps"]
        if step["kind"] == kind and step["is_report"]
    ]
    return f"{sum(step['passed'] for step in steps)}/{len(steps)}" if steps else "-"


# The results table -----------------------------------------------------------------------------


def table(results: dict[str, Any]) -> str:
    """The results as Markdown: an overview, then every expectation next to what was seen."""
    lines = [
        "# Validation results",
        "",
        "Generated by `validation/run.py`. Do not edit by hand.",
        "",
        f"Hollowtrace {results['hollowtrace']}, {results['date']}, {results['system']}.",
        "",
        "Adapted cases use public data or simulators with a scripted agent and faults that we "
        "injected. They test Hollowtrace. They are not benchmark scores.",
        "",
        "The three counts are Hollowtrace reports that matched the expected findings word for "
        "word: on intact input, with a fault, and after the correction.",
        "",
        "| Case | Detector | Ran as | Source | Controls | Faults | Corrected | Result |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for case in results["cases"]:
        cells = [
            case["title"],
            case["detector"],
            case["ran_as"],
            "<br>".join(f"`{revision}`" for revision in case["revisions"]),
            *(tally(case, kind) for kind in ("control", "fault", "corrected")),
            case["status"],
        ]
        lines.append(f"| {' | '.join(cells)} |")
    for case in results["cases"]:
        lines += ["", f"## {case['title']}", "", f"`{case['command']}`", ""]
        lines += [f"Expected: {case['expectation']}.", ""]
        lines += [f"- Incomplete: {reason}" for reason in case["reasons"]]
        for run in case["runs"]:
            environment = run["environment"]
            packages = ", ".join(f"{k} {v}" for k, v in environment["packages"].items())
            variant = f"**{run['variant']}**: " if run["variant"] else ""
            lines += [
                f"{variant}Python {environment['python']}, {environment['os']}, "
                f"{environment['filesystem']}. {packages}.",
                "",
                "| Step | Expected | Observed | |",
                "| --- | --- | --- | --- |",
            ]
            for step in run["steps"]:
                mark = "ok" if step["passed"] else "**mismatch**"
                expected, observed = _cell(step["expected"]), _cell(step["observed"])
                shown = "as expected" if step["passed"] else observed
                lines.append(f"| {step['name']} | {expected} | {shown} | {mark} |")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _cell(value: Any) -> str:
    if isinstance(value, dict) and set(value) == {"status", "findings", "errors"}:
        return "<br>".join(
            [value["status"], *(f"`{x}`" for x in value["findings"] + value["errors"])]
        )
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = text if len(text) <= 160 else f"{text[:157]}..."
    return text.replace("|", "\\|").replace("\n", " ")


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    names = [spec.case_id for spec in CASES]
    parser.add_argument("cases", nargs="*", metavar="CASE", help=f"any of: {', '.join(names)}")
    parser.add_argument(
        "--record", action="store_true", help="also update the results in validation/results/"
    )
    options = parser.parse_args(arguments)
    if isinstance(sys.stdout, io.TextIOWrapper):  # Windows consoles cannot show every character
        sys.stdout.reconfigure(errors="backslashreplace")
    if unknown := sorted(set(options.cases) - set(names)):
        parser.error(f"unknown case {unknown[0]}; choose from {', '.join(names)}")
    if options.record and options.cases:
        parser.error("--record needs all seven cases")
    chosen = [spec for spec in CASES if not options.cases or spec.case_id in options.cases]

    results = []
    with tempfile.TemporaryDirectory(prefix="hollowtrace-", ignore_cleanup_errors=True) as name:
        outside = Path(name)
        blocked = {spec.case_id: not_ready(spec) for spec in chosen}
        wanted = {e for s in chosen if not blocked[s.case_id] for e in s.environments}
        if wanted:
            wheel = build_wheel(outside)
            for environment in sorted(wanted):
                install(wheel, environment)
        for spec in chosen:
            reasons = blocked[spec.case_id]
            case = incomplete(spec, reasons) if reasons else run_case(spec, outside)
            results.append(case)
            print(f"{case['status']:<10} {spec.case_id}", flush=True)
            for reason in case["reasons"]:
                print(f"           {reason}", flush=True)
            for run in case["runs"]:
                for step in run["steps"]:
                    if not step["passed"]:
                        print(f"           mismatch: {step['name']}", flush=True)
                        print(f"             expected {_cell(step['expected'])}", flush=True)
                        print(f"             observed {_cell(step['observed'])}", flush=True)

    environments = [run["environment"] for case in results for run in case["runs"]]
    report = {
        "date": datetime.now(UTC).date().isoformat(),
        "hollowtrace": environments[0]["packages"]["hollowtrace"] if environments else "not run",
        "system": environments[0]["os"] if environments else "not run",
        "cases": results,
    }
    folder = LATEST
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "results.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    (folder / "RESULTS.md").write_text(table(report), encoding="utf-8", newline="\n")
    if options.record:
        RECORDED.mkdir(exist_ok=True)
        for file in ("results.json", "RESULTS.md"):
            shutil.copyfile(LATEST / file, RECORDED / file)
        folder = RECORDED

    statuses = [case["status"] for case in results]
    print(f"\n{statuses.count('passed')} of {len(chosen)} cases passed. Details: {folder}")
    if "incomplete" in statuses:
        print("Incomplete cases are not passes. Run: python validation/prepare.py")
        return 2
    return 1 if "failed" in statuses else 0


if __name__ == "__main__":
    raise SystemExit(main())
