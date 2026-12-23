"""What every validation case shares: exact expectations, blocked network, sanitized results.

A case states what a report must contain, word for word, before it looks at it. Anything
missing, extra or different fails the step.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import tempfile
import traceback
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any, Literal

import hollowtrace
from hollowtrace import Report

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"

Kind = Literal["control", "fault", "corrected", "observation"]


@dataclass
class Case:
    """Collects the steps of one case. ``live`` is the upstream source, or None in CI."""

    case_id: str
    live: Path | None = None
    variant: str | None = None
    steps: list[dict[str, Any]] = field(default_factory=list)
    numbers: dict[str, Any] = field(default_factory=dict)

    def report(
        self,
        name: str,
        kind: Kind,
        report: Report,
        *,
        status: str,
        findings: Iterable[str] = (),
        errors: Iterable[str] = (),
    ) -> None:
        """Compare a whole report: its status, every finding and every error."""
        expected = {"status": status, "findings": sorted(findings), "errors": sorted(errors)}
        self.equal(name, kind, outcome(report), expected, is_report=True)

    def equal(
        self, name: str, kind: Kind, observed: Any, expected: Any, *, is_report: bool = False
    ) -> None:
        """Compare anything else, exactly."""
        self.steps.append(
            {
                "name": name,
                "kind": kind,
                "is_report": is_report,
                "expected": expected,
                "observed": observed,
                "passed": observed == expected,
            }
        )

    @property
    def passed(self) -> bool:
        return bool(self.steps) and all(step["passed"] for step in self.steps)

    def require(self) -> None:
        """Raise on the first step that did not match. The test suite calls this."""
        assert self.steps, f"{self.case_id} ran no steps"
        for step in self.steps:
            assert step["observed"] == step["expected"], f"{self.case_id}: {step['name']}"


def outcome(report: Report) -> dict[str, Any]:
    """A report as plain lines that a person can read and a test can compare."""
    return {
        "status": report.status,
        "findings": sorted(_line(f.code, f.where, f.count) for f in report.findings),
        "errors": sorted(_line(e.code, e.where, None) for e in report.errors),
    }


def _line(code: str, where: Any, count: int | None) -> str:
    if "scenario" in where:
        return f"{code}: {where['scenario']}, {where['event']}"
    call = f"{where.get('tool', '-')} {where.get('call_id', '-')}"
    place = f" {where['path']}" if "path" in where else ""
    requests = where.get("requests") or ([where["request"]] if "request" in where else [])
    seen = f" in request {', '.join(map(str, requests))}" if requests else ""
    return f"{code}: {call}{place}{f' x{count}' if count is not None else ''}{seen}"


def places(report: Report) -> list[str]:
    """Every affected place in order: its path, then the key of the record it belongs to."""
    shown = []
    for finding in report.findings:
        for item in finding.instances:
            entry = item.to_dict(show_keys=True)
            key = " ".join(f"{name}={value}" for name, value in entry.get("key", {}).items())
            shown.append(f"{entry['path']} {key}".strip())
    return shown


def hidden_loss(lost: str, judged_by: str, still_correct: bool) -> dict[str, Any]:
    """Whether a check of the outcome alone would have missed a loss that was reported."""
    return {"lost": lost, "judged_by": judged_by, "still_correct": still_correct}


def scenario_table(report: Report) -> dict[str, dict[str, Any]]:
    """Retention, persistence and revival of every GhostMemory scenario, kept apart."""
    return {
        row["scenario"]: {key: row[key] for key in ("retained", "persisted", "revived")}
        for row in report.details["scenarios"]
    }


def fixture(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


@contextmanager
def disposable_directory() -> Iterator[Path]:
    """A new directory that only this run uses."""
    root = Path(tempfile.mkdtemp(prefix="hollowtrace-case-"))
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


def block_network() -> list[str]:
    """Refuse every connection that leaves this machine and keep a list of attempts.

    This uses an audit hook, so libraries cannot opt out of it from Python code. Loopback
    stays open because asyncio needs it on Windows.
    """
    attempts: list[str] = []
    addressed = {"socket.connect": 1, "socket.sendto": 1, "socket.sendmsg": 1}
    named = {"socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr"}

    def hook(event: str, arguments: tuple[Any, ...]) -> None:
        if event in addressed:
            address = arguments[addressed[event]]
            host = address[0] if isinstance(address, tuple) else None
        elif event in named:
            host = arguments[0]
        else:
            return
        if host in (None, "", "127.0.0.1", "::1", "localhost"):
            return
        attempts.append(event)
        raise OSError("outbound connections are blocked during validation")

    sys.addaudithook(hook)
    return attempts


def filesystem(path: Path) -> str:
    """The filesystem that holds ``path``, because some bugs depend on it."""
    if sys.platform == "win32":
        import ctypes

        name = ctypes.create_unicode_buffer(64)
        root = path.resolve().anchor
        ok = ctypes.windll.kernel32.GetVolumeInformationW(
            root, None, 0, None, None, None, name, len(name)
        )
        return name.value if ok else "unknown"
    best = ("", "unknown")
    mounts = Path("/proc/mounts")
    for line in mounts.read_text(encoding="utf-8").splitlines() if mounts.exists() else ():
        _, mount, kind, *_ = line.split()
        if path.resolve().is_relative_to(mount) and len(mount) > len(best[0]):
            best = (mount, kind)
    return best[1]


def operating_system() -> str:
    if sys.platform == "win32":
        build = sys.getwindowsversion().build  # Windows 11 still calls itself 10.0
        return f"Windows {'11' if build >= 22000 else '10'} (build {build})"
    return f"{platform.system()} {platform.release()}"


def main(
    run: Callable[[Case], None],
    *,
    case_id: str,
    packages: tuple[str, ...] = (),
    freeze: tuple[str, Callable[[Path, str | None], Any]] | None = None,
) -> int:
    """Run one case as a script against the installed package. Used by ``validation/run.py``."""
    parser = argparse.ArgumentParser(description=run.__doc__)
    parser.add_argument("--live", type=Path, required=True, help="directory of pinned sources")
    parser.add_argument("--out", type=Path, help="where to write the result")
    parser.add_argument("--variant", help="which pinned environment this is")
    parser.add_argument("--freeze", action="store_true", help="record the fixture again")
    options = parser.parse_args()

    attempts = block_network()
    if options.freeze:
        if freeze is None:
            parser.error("this case has nothing to record")
        name, record = freeze
        text = json.dumps(
            record(options.live.resolve(), options.variant), indent=1, ensure_ascii=False
        )
        (FIXTURES / name).write_text(text + "\n", encoding="utf-8", newline="\n")
        print(f"recorded {name}")
        return 0
    installed = Path(hollowtrace.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    case = Case(case_id, options.live.resolve(), options.variant)
    crash: str | None = None
    try:
        run(case)
    except Exception as error:
        traceback.print_exc()
        crash = type(error).__name__
    case.equal("Uses the installed package", "observation", installed, True)
    case.equal("Outbound connection attempts", "observation", len(attempts), 0)
    result = {
        "variant": options.variant,
        "passed": case.passed and crash is None,
        "crashed_with": crash,
        "steps": case.steps,
        "numbers": case.numbers,
        "environment": {
            "python": platform.python_version(),
            "os": operating_system(),
            "filesystem": filesystem(Path(tempfile.gettempdir())),
            "packages": {name: metadata.version(name) for name in ("hollowtrace", *packages)},
        },
    }
    text = json.dumps(result, indent=2)
    if options.out:
        options.out.write_text(text + "\n", encoding="utf-8", newline="\n")
    else:
        print(text)
    return 0 if result["passed"] else 1
