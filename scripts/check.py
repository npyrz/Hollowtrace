"""Run every release check with one command: ``python scripts/check.py``.

Setup: ``python -m pip install -e ".[dev]"`` in a virtual environment.
Each step must run and pass. A step that cannot run counts as a failure, never as a pass.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class StepFailed(Exception):
    """A check ran and did not pass, or could not run at all."""


@dataclass(frozen=True)
class Step:
    name: str
    run: Callable[[], None]


def run(*command: str, cwd: Path = ROOT) -> None:
    """Run a command with this interpreter's environment and fail on a nonzero exit."""
    result = subprocess.run(command, cwd=cwd, check=False)
    if result.returncode != 0:
        raise StepFailed(f"exit code {result.returncode}")


def python(*arguments: str, cwd: Path = ROOT) -> None:
    run(sys.executable, *arguments, cwd=cwd)


STEPS = [
    Step("format", lambda: python("-m", "ruff", "format", "--check", ".")),
    Step("lint", lambda: python("-m", "ruff", "check", ".")),
    Step("types", lambda: python("-m", "mypy")),
    Step("tests", lambda: python("-m", "pytest", "-q")),
]


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    failed = []
    for step in STEPS:
        print(f"\n== {step.name}", flush=True)
        started = time.perf_counter()
        try:
            step.run()
        except (StepFailed, OSError) as error:
            failed.append(step.name)
            print(f"-- {step.name} failed: {error}", flush=True)
        else:
            print(f"-- {step.name} passed in {time.perf_counter() - started:.1f}s", flush=True)
    print(f"\n{len(STEPS) - len(failed)} of {len(STEPS)} checks passed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
